#include <atomic>
#include <chrono>
#include "pycauset/core/MemoryGovernor.hpp"
#include <algorithm>
#include <fstream>

#include <mutex>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <pdh.h>
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "pdh.lib")
#pragma comment(lib, "psapi.lib")
#endif
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <unistd.h>
#else
#include <sys/sysinfo.h>
#include <unistd.h>
#endif

namespace pycauset {
namespace core {

namespace {
std::optional<uint64_t> read_u64(const std::string& path) {
    std::ifstream f(path);
    std::string word;
    if (!(f >> word) || word == "max") return std::nullopt;
    try {
        return static_cast<uint64_t>(std::stoull(word));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}
}  // namespace

bool read_psi_totals(const std::string& path, uint64_t& some_us, uint64_t& full_us) {
    std::ifstream f(path);
    if (!f) return false;
    std::string kind, field;
    bool some = false, full = false;
    while (f >> kind) {
        // kind avg10=.. avg60=.. avg300=.. total=N
        for (int i = 0; i < 4 && (f >> field); ++i) {
            if (field.rfind("total=", 0) != 0) continue;
            uint64_t v = 0;
            try {
                v = std::stoull(field.substr(6));
            } catch (const std::exception&) {
                return false;
            }
            if (kind == "some") some_us = v, some = true;
            else if (kind == "full") full_us = v, full = true;
        }
    }
    return some && full;
}

std::optional<CgroupMemory> read_cgroup_memory(const std::string& self_cgroup_file, const std::string& cgroup_root) {
    std::ifstream self(self_cgroup_file);
    std::string line;
    std::optional<CgroupMemory> best;
    auto consider = [&](const std::string& dir, const char* limit_name, const char* usage_name, const char* inactive_key) {
        const auto limit = read_u64(dir + "/" + limit_name);
        // v1 reports "no limit" as a huge number (PAGE_COUNTER_MAX pages).
        if (!limit || *limit >= (uint64_t{1} << 62)) return;
        uint64_t usage = read_u64(dir + "/" + usage_name).value_or(0);
        // Usage counts the page cache; its inactive part is reclaimed before an OOM kill (the
        // working-set figure docker and the kubelet use). Without this, a job that wrote big
        // files would see no room and put everything in files.
        std::ifstream stat(dir + "/memory.stat");
        std::string key;
        uint64_t value = 0;
        while (stat >> key >> value) {
            if (key == inactive_key) {
                usage -= std::min(usage, value);
                break;
            }
        }
        if (!best || (*limit > usage ? *limit - usage : 0) < (best->limit > best->usage ? best->limit - best->usage : 0)) {
            best = CgroupMemory{*limit, usage};
        }
    };
    // Each level from the process's cgroup up to the root: a parent's limit binds too.
    auto walk = [&](std::string base, std::string rel, const char* limit_name, const char* usage_name, const char* inactive_key) {
        while (true) {
            consider(base + rel, limit_name, usage_name, inactive_key);
            if (rel.empty() || rel == "/") break;
            rel = rel.substr(0, rel.find_last_of('/'));
        }
    };
    while (std::getline(self, line)) {
        // "hierarchy-id:controllers:path"; v2 is "0::path".
        const auto a = line.find(':'), b = line.find(':', a + 1);
        if (a == std::string::npos || b == std::string::npos) continue;
        const std::string controllers = line.substr(a + 1, b - a - 1), path = line.substr(b + 1);
        if (controllers.empty()) {
            walk(cgroup_root, path == "/" ? "" : path, "memory.max", "memory.current", "inactive_file");
        } else if (("," + controllers + ",").find(",memory,") != std::string::npos) {
            walk(cgroup_root + "/memory", path == "/" ? "" : path, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file");
        }
    }
    return best;
}

MemoryGovernor& MemoryGovernor::instance() {
    // Intentionally leaked: objects made or freed during interpreter finalization may still
    // ask it, and the destruction order of a Meyers singleton is undefined then.
    static MemoryGovernor* instance = new MemoryGovernor();
    return *instance;
}

MemoryGovernor::MemoryGovernor() {
    refresh_system_stats();
    // Default safety margin: 10% of total RAM or 2GB, whichever is smaller
    uint64_t ten_percent = cached_total_ram_ / 10;
    uint64_t two_gb = 2ULL * 1024 * 1024 * 1024;
    safety_margin_ = std::min(ten_percent, two_gb);

    // Default pinned memory limit:
    // min(SystemRAM * 0.5, FreeRAM * 0.8, 8GB)
    max_pinned_memory_ = compute_dynamic_pinning_budget();
}

MemoryGovernor::~MemoryGovernor() {
}

void MemoryGovernor::refresh_system_stats() const {
    // At most every 20 ms: reading /proc/meminfo (or the OS equivalent) on every allocation
    // and every kernel's direct-path check cost ~6 us each, most of a small operation.
    // Storage placement is a heuristic, never a result.
    {
        using clock = std::chrono::steady_clock;
        static std::atomic<int64_t> last_ns{0};
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
        const int64_t prev = last_ns.load(std::memory_order_relaxed);
        if (prev != 0 && now - prev < 20'000'000 && cached_total_ram_ != 0) return;
        last_ns.store(now, std::memory_order_relaxed);
    }
#ifdef _WIN32
    MEMORYSTATUSEX statex;
    statex.dwLength = sizeof(statex);
    if (GlobalMemoryStatusEx(&statex)) {
        cached_total_ram_ = statex.ullTotalPhys;
        cached_available_ram_ = statex.ullAvailPhys;
    } else {
        // Fallback if API fails (unlikely)
        cached_available_ram_ = 1024 * 1024 * 1024; // Assume 1GB free
    }
#elif defined(__APPLE__)
    int mib[2];
    int64_t physical_memory;
    size_t length;

    // Get Total RAM
    mib[0] = CTL_HW;
    mib[1] = HW_MEMSIZE;
    length = sizeof(int64_t);
    sysctl(mib, 2, &physical_memory, &length, NULL, 0);
    cached_total_ram_ = physical_memory;

    // Get Free/Available RAM. macOS's "free" page count is strictly free pages,
    // which excludes the reclaimable file cache and reads artificially low right
    // after a build or a big mmap write, so a tiny object can be wrongly routed
    // to disk. Use free + inactive pages (inactive pages are clean and reclaimable
    // without swapping), mirroring the Linux MemAvailable fix below.
    mach_msg_type_number_t count = HOST_VM_INFO_COUNT;
    vm_statistics_data_t vm_stat;
    if (host_statistics(mach_host_self(), HOST_VM_INFO, (host_info_t)&vm_stat, &count) == KERN_SUCCESS) {
        uint64_t available_pages = (uint64_t)vm_stat.free_count + (uint64_t)vm_stat.inactive_count;
        cached_available_ram_ = available_pages * sysconf(_SC_PAGESIZE);
    } else {
         cached_available_ram_ = 1024 * 1024 * 1024; // Assume 1GB
    }
#else
    // Linux: sysinfo().freeram reports MemFree, which excludes reclaimable page
    // cache and reads artificially low right after a build (most RAM sits in
    // cache), causing can_fit_in_ram()/request_ram() to wrongly route small and
    // bit-matrix operations to disk/streaming. Use MemAvailable from
    // /proc/meminfo (the kernel's "memory available without swapping" estimate)
    // instead. Fall back to sysinfo() if /proc/meminfo is unavailable.
    uint64_t mem_available = 0;
    uint64_t mem_total = 0;
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        while (meminfo >> key) {
            if (key == "MemAvailable:") {
                if (meminfo >> kb) mem_available = kb * 1024;
            } else if (key == "MemTotal:") {
                if (meminfo >> kb) mem_total = kb * 1024;
            }
        }
    }
    if (mem_available == 0) {
        struct sysinfo info;
        if (sysinfo(&info) == 0) {
            mem_total = (uint64_t)info.totalram * info.mem_unit;
            mem_available = (uint64_t)info.freeram * info.mem_unit;
        } else {
            mem_available = 1024 * 1024 * 1024; // Assume 1GB free
        }
    }
    if (const auto cg = read_cgroup_memory()) {
        // The cgroup's room (limit minus working set).
        mem_total = mem_total ? std::min(mem_total, cg->limit) : cg->limit;
        mem_available = std::min(mem_available, cg->limit > cg->usage ? cg->limit - cg->usage : uint64_t{0});
    }
    if (mem_total != 0) cached_total_ram_ = mem_total;
    cached_available_ram_ = mem_available;
#endif
}

namespace {
// The state of the pressure readings (one copy per process: CLAUDE.md's Windows rule).
struct PressureState {
    std::mutex m;
    std::chrono::steady_clock::time_point last{};
    PressureReading reading;
    bool have = false;
#ifdef _WIN32
    HANDLE low = nullptr;  // the OS's low-memory notification
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER modified = nullptr;
    bool pdh_tried = false;
#elif !defined(__APPLE__)
    std::string psi_path;  // the cgroup's memory.pressure, else the system's
    bool psi_tried = false, psi = false;
    uint64_t some_us = 0, full_us = 0;
    double some_ema = 0, full_ema = 0;
#endif
};
PressureState& pressure_state() {
    static PressureState* s = new PressureState();
    return *s;
}

#if !defined(_WIN32) && !defined(__APPLE__)
std::string find_psi_path() {
    // cgroup v2: the process's own cgroup has a memory.pressure (the root does not); a stall
    // there is what the container's limit causes. Otherwise the system's.
    std::ifstream self("/proc/self/cgroup");
    std::string line;
    while (std::getline(self, line)) {
        if (line.rfind("0::", 0) != 0) continue;
        std::string rel = line.substr(3);
        if (rel.empty() || rel == "/") break;
        const std::string p = "/sys/fs/cgroup" + rel + "/memory.pressure";
        uint64_t a = 0, b = 0;
        if (read_psi_totals(p, a, b)) return p;
    }
    return "/proc/pressure/memory";
}
#endif
}  // namespace

void MemoryGovernor::set_pressure_override(int level) {
    // The cached reading goes too: within its 50 ms the old level was still reported, so a
    // test's placement right after setting "high" went by the machine's level (CI, a fast runner).
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    pressure_override_.store(level);
    st.have = false;
    if (level >= 0) last_level_.store(std::min(level, 2), std::memory_order_relaxed);
}

PressureReading MemoryGovernor::read_pressure() {
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    const auto now = std::chrono::steady_clock::now();
    if (st.have && now - st.last < std::chrono::milliseconds(50)) return st.reading;
    const double dt = st.have ? std::chrono::duration<double>(now - st.last).count() : 0.0;
    st.last = now;
    PressureReading r;
    r.total = get_total_system_ram();
    r.available = get_available_system_ram();
    r.floor = safety_margin_.load();
#ifdef _WIN32
    if (st.low == nullptr) st.low = CreateMemoryResourceNotification(LowMemoryResourceNotification);
    BOOL low = FALSE;
    if (st.low != nullptr && QueryMemoryResourceNotification(st.low, &low)) r.os_low = low != FALSE;
    (void)dt;
    if (!st.pdh_tried) {
        // The modified (unwritten) page list: a performance counter, readable without privileges.
        st.pdh_tried = true;
        PDH_HQUERY q = nullptr;
        if (PdhOpenQueryW(nullptr, 0, &q) == ERROR_SUCCESS) {
            if (PdhAddEnglishCounterW(q, L"\\Memory\\Modified Page List Bytes", 0, &st.modified) == ERROR_SUCCESS)
                st.query = q;
            else
                PdhCloseQuery(q);
        }
    }
    if (st.query != nullptr && PdhCollectQueryData(st.query) == ERROR_SUCCESS) {
        PDH_FMT_COUNTERVALUE v;
        if (PdhGetFormattedCounterValue(st.modified, PDH_FMT_LARGE, nullptr, &v) == ERROR_SUCCESS && v.largeValue > 0)
            r.system_dirty = static_cast<uint64_t>(v.largeValue);
    }
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc))
        r.process_private = pmc.PrivateUsage;
#elif !defined(__APPLE__)
    if (!st.psi_tried) {
        st.psi_tried = true;
        st.psi_path = find_psi_path();
        st.psi = read_psi_totals(st.psi_path, st.some_us, st.full_us);
    } else if (st.psi) {
        uint64_t some = 0, full = 0;
        if (read_psi_totals(st.psi_path, some, full) && dt > 0) {
            // Stalled microseconds over the elapsed ones, smoothed over about a second: one
            // short stall does not make a "high", a lasting one does within a second.
            const double us = dt * 1e6, a = dt / (dt + 1.0);
            const double s = std::min(1.0, static_cast<double>(some - std::min(some, st.some_us)) / us);
            const double f = std::min(1.0, static_cast<double>(full - std::min(full, st.full_us)) / us);
            st.some_ema += a * (s - st.some_ema);
            st.full_ema += a * (f - st.full_ema);
            st.some_us = some;
            st.full_us = full;
        }
    }
    if (st.psi) {
        r.stall = st.some_ema;
        r.full_stall = st.full_ema;
    }
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        while (meminfo >> key >> kb) {
            if (key == "Dirty:" || key == "Writeback:") r.system_dirty += kb * 1024;
            meminfo.ignore(64, '\n');
        }
    }
    {
        std::ifstream statm("/proc/self/statm");
        uint64_t size = 0, resident = 0, shared = 0;
        if (statm >> size >> resident >> shared)
            r.process_private = (resident - std::min(resident, shared)) * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    }
#endif
    // The levels. High: the available memory below the floor, the OS's low-memory signal, or
    // tasks waiting for memory a large part of the time (PSI: a third of the time for some task,
    // a tenth for all of them). Rising: below twice the floor, or waiting has begun.
    // A reserve above half the RAM is a test setting or a mistake: no write-behind can meet it,
    // so it does not make the level high (it still decides placement).
    // Unwritten file data of the whole machine counts too (another program writing a lot, or
    // a writer that reports nothing): it is memory the OS can only give back at the disk's pace.
    // Rising past 1/16 of the RAM (at least 1 GiB), high past 1/8.
    const bool usable_floor = r.floor <= r.total / 2;
    const uint64_t dirty_rising = std::max<uint64_t>(r.total / 16, uint64_t{1} << 30);
    const bool high = (usable_floor && r.available < r.floor) || r.os_low || r.stall >= 0.30 || r.full_stall >= 0.10 ||
                      (r.total != 0 && r.system_dirty > std::max(r.total / 8, 2 * dirty_rising));
    const bool rising = (usable_floor && r.available < 2 * r.floor) || r.stall >= 0.05 || r.full_stall >= 0.02 ||
                        r.system_dirty > dirty_rising;
    r.level = high ? MemoryPressure::high : rising ? MemoryPressure::rising : MemoryPressure::none;
    if (const int o = pressure_override_.load(); o >= 0) r.level = static_cast<MemoryPressure>(std::min(o, 2));
    last_level_.store(static_cast<int>(r.level), std::memory_order_relaxed);
    st.reading = r;
    st.have = true;
    return r;
}

uint64_t MemoryGovernor::get_total_system_ram() const {
    // Total RAM doesn't change, but we refresh to be safe/consistent
    if (cached_total_ram_ == 0) refresh_system_stats();
    return cached_total_ram_;
}

uint64_t MemoryGovernor::get_available_system_ram() const {
    refresh_system_stats();
    return cached_available_ram_;
}

uint64_t MemoryGovernor::get_safety_margin() const {
    return safety_margin_;
}

void MemoryGovernor::set_safety_margin(uint64_t bytes) {
    safety_margin_ = bytes;
}

void MemoryGovernor::reset_for_testing() {
    pinned_memory_usage_ = 0;
    pinning_budget_override_ = false;
    // Not the safety margin or the cached stats: they are system dependent.
}

bool MemoryGovernor::can_fit_in_ram(size_t size_bytes) const {
    refresh_system_stats();
    const uint64_t available = cached_available_ram_;
    const uint64_t margin = safety_margin_;
    // The OS's pressure (MEMORY_SAFETY.md 3.6): while memory is getting short a new object needs
    // twice the margin above it; while it is short only objects up to 64 MB go to RAM (a file's
    // pages are the OS's to reclaim, private memory is not). A reading at most 50 ms old.
    switch (const_cast<MemoryGovernor*>(this)->read_pressure().level) {
        case MemoryPressure::high:
            return size_bytes <= (uint64_t{64} << 20) && available > size_bytes + margin;
        case MemoryPressure::rising:
            return available > size_bytes + 2 * margin;
        default:
            return available > size_bytes + margin;
    }
}

bool MemoryGovernor::try_pin_memory(size_t size_bytes) {
    // We use a CAS loop or just atomic operations since we only care about the total
    uint64_t current = pinned_memory_usage_.load();
    while (true) {
        if (current + size_bytes > max_pinned_memory_) {
            return false;
        }
        if (pinned_memory_usage_.compare_exchange_weak(current, current + size_bytes)) {
            return true;
        }
        // If CAS failed, 'current' is updated to the new value, loop again
    }
}

void MemoryGovernor::unpin_memory(size_t size_bytes) {
    pinned_memory_usage_ -= size_bytes;
    // Sanity check (underflow protection)
    if (pinned_memory_usage_ > max_pinned_memory_ * 2) { // Wrapped around
        pinned_memory_usage_ = 0; 
    }
}

uint64_t MemoryGovernor::get_pinned_memory_usage() const {
    return pinned_memory_usage_;
}

uint64_t MemoryGovernor::get_max_pinned_memory() const {
    return max_pinned_memory_;
}

void MemoryGovernor::set_max_pinned_memory(uint64_t bytes) {
    max_pinned_memory_ = bytes;
}

void MemoryGovernor::set_pinning_budget_override(uint64_t bytes) {
    max_pinned_memory_ = bytes;
    pinning_budget_override_ = true;
}

void MemoryGovernor::clear_pinning_budget_override() {
    pinning_budget_override_ = false;
}

bool MemoryGovernor::has_pinning_budget_override() const {
    return pinning_budget_override_.load();
}

uint64_t MemoryGovernor::compute_dynamic_pinning_budget() const {
    refresh_system_stats();

    uint64_t total = cached_total_ram_.load();
    uint64_t available = cached_available_ram_.load();
    if (total == 0 || available == 0) return 0;

    uint64_t half_total = total / 2;
    uint64_t eighty_percent_free = (available * 8) / 10;
    uint64_t eight_gb = 8ULL * 1024 * 1024 * 1024;

    return std::min({half_total, eighty_percent_free, eight_gb});
}

void MemoryGovernor::apply_dynamic_pinning_budget() {
    if (pinning_budget_override_.load()) return;
    max_pinned_memory_ = compute_dynamic_pinning_budget();
}

} // namespace core
} // namespace pycauset
