#include <atomic>
#include <chrono>
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <string_view>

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
#include <pthread.h>
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <unistd.h>
#else
#include <pthread.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#endif

namespace pycauset {
namespace core {

namespace {
// When refresh_system_stats last read the system (0: read on the next call).
std::atomic<int64_t> g_stats_ns{0};

// A file of /proc or of a cgroup, whole, and the figures in it: one read and a search for each figure. Taken from the stream
// a word at a time, every word of every line, a reading was 73,000 instructions, more than most calls that ask for it.
std::string text_of(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::string text;
    char part[4096];
    while (f.read(part, sizeof part), f.gcount() > 0) text.append(part, static_cast<size_t>(f.gcount()));
    return text;
}
// The number at `at`, past blanks, which then stands behind it. None: no number ("max", the end of the text).
std::optional<uint64_t> number(std::string_view text, size_t& at) {
    at = std::min(text.find_first_not_of(" \t", at), text.size());
    uint64_t v = 0;
    const auto [end, error] = std::from_chars(text.data() + at, text.data() + text.size(), v);
    if (error != std::errc()) return std::nullopt;
    at = static_cast<size_t>(end - text.data());
    return v;
}
std::optional<uint64_t> number(std::string_view text) {
    size_t at = 0;
    return number(text, at);
}
// The number on the line that starts with the word `key`; 0 without one.
uint64_t figure(std::string_view text, std::string_view key) {
    for (size_t at = text.find(key); at != std::string_view::npos; at = text.find(key, at + 1)) {
        const size_t end = at + key.size();
        if ((at == 0 || text[at - 1] == '\n') && end < text.size() && text[end] == ' ') return number(text.substr(end)).value_or(0);
    }
    return 0;
}

#if !defined(_WIN32) && !defined(__APPLE__)
// This process's resident bytes: private memory, and pages of mapped files (statm's shared: RssFile + RssShmem).
struct OwnPages {
    uint64_t anonymous = 0, files = 0;
};
OwnPages own_pages() {
    const std::string text = text_of("/proc/self/statm");
    size_t at = 0;
    number(text, at);  // (the address space)
    const uint64_t resident = number(text, at).value_or(0), shared = std::min(resident, number(text, at).value_or(0));
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    return {(resident - shared) * page, shared * page};
}
#endif
}  // namespace

bool read_psi_totals(const std::string& path, uint64_t& some_us, uint64_t& full_us) {
    const std::string text = text_of(path);
    // kind avg10=.. avg60=.. avg300=.. total=N
    const auto total = [&](const char* kind, uint64_t& us) {
        size_t at = text.find("total=", std::min(text.find(kind), text.size()));
        if (at == std::string::npos) return false;
        const auto v = number(text, at += 6);
        if (v) us = *v;
        return v.has_value();
    };
    return total("some ", some_us) && total("full ", full_us);
}

std::optional<CgroupMemory> read_cgroup_memory(const std::string& self_cgroup_file, const std::string& cgroup_root) {
    std::optional<CgroupMemory> best;
    auto consider = [&](const std::string& dir, const char* limit_name, const char* usage_name, const char* prefix) {
        const auto limit = number(text_of(dir + "/" + limit_name));
        // v1 reports "no limit" as a huge number (PAGE_COUNTER_MAX pages).
        if (!limit || *limit >= (uint64_t{1} << 62)) return;
        uint64_t usage = number(text_of(dir + "/" + usage_name)).value_or(0);
        // Usage counts the page cache. Its clean part, active or inactive, is reclaimed before an
        // OOM kill, as MemAvailable counts it on the host; dirty and under-writeback pages are
        // not (yet). Counting only the inactive part as room (the working-set figure docker and
        // the kubelet use) made a file just written or read count as used: the next call saw
        // no room and was refused, or claimed half, by order alone (bug catalog 688).
        // v2's keys are active_file / inactive_file / file_dirty / file_writeback; v1's are the
        // hierarchical total_active_file / total_inactive_file / total_dirty / total_writeback.
        const std::string p = prefix;
        const bool v1 = !p.empty();
        const std::string stat = text_of(dir + "/memory.stat");
        const uint64_t file = figure(stat, p + "active_file") + figure(stat, p + "inactive_file");
        const uint64_t unclean = figure(stat, v1 ? p + "dirty" : "file_dirty") + figure(stat, v1 ? p + "writeback" : "file_writeback");
        const uint64_t reclaimable = std::min(usage, file > unclean ? file - unclean : 0);
        usage -= reclaimable;
        if (!best || (*limit > usage ? *limit - usage : 0) < (best->limit > best->usage ? best->limit - best->usage : 0)) {
            best = CgroupMemory{*limit, usage, reclaimable, std::min(file, unclean)};
        }
    };
    // Each level from the process's cgroup up to the root: a parent's limit binds too.
    auto walk = [&](std::string base, std::string rel, const char* limit_name, const char* usage_name, const char* prefix) {
        while (true) {
            consider(base + rel, limit_name, usage_name, prefix);
            if (rel.empty() || rel == "/") break;
            rel = rel.substr(0, rel.find_last_of('/'));
        }
    };
    const std::string self = text_of(self_cgroup_file) + "\n";
    for (size_t start = 0, end; (end = self.find('\n', start)) != std::string::npos; start = end + 1) {
        const std::string line = self.substr(start, end - start);
        // "hierarchy-id:controllers:path"; v2 is "0::path".
        const auto a = line.find(':'), b = line.find(':', a + 1);
        if (a == std::string::npos || b == std::string::npos) continue;
        const std::string controllers = line.substr(a + 1, b - a - 1), path = line.substr(b + 1);
        if (controllers.empty()) {
            walk(cgroup_root, path == "/" ? "" : path, "memory.max", "memory.current", "");
        } else if (("," + controllers + ",").find(",memory,") != std::string::npos) {
            walk(cgroup_root + "/memory", path == "/" ? "" : path, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_");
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
}

MemoryGovernor::~MemoryGovernor() {
}

void MemoryGovernor::refresh_system_stats() const {
    // At most every 20 ms: reading /proc/meminfo (or the OS equivalent) on every allocation
    // and every kernel's direct-path check cost ~6 us each, most of a small operation.
    // Storage placement is a heuristic, never a result.
    {
        using clock = std::chrono::steady_clock;
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
        const int64_t prev = g_stats_ns.load(std::memory_order_relaxed);
        if (prev != 0 && now - prev < 20'000'000 && cached_total_ram_ != 0) return;
        g_stats_ns.store(now, std::memory_order_relaxed);
    }
#ifdef _WIN32
    MEMORYSTATUSEX statex;
    statex.dwLength = sizeof(statex);
    if (GlobalMemoryStatusEx(&statex)) {
        cached_total_ram_ = statex.ullTotalPhys;
        // The available list (free, zeroed and standby pages): a working set's pages, the
        // process's resident file pages included, are outside it already.
        cached_available_ram_ = statex.ullAvailPhys;
        // The commit room (ullAvailPageFile: the commit limit less the commit charge) bounds the
        // private allocations only. Private memory past it makes Windows grow the page file and
        // page the machine; with other programs' committed memory it can run out while physical
        // memory is still free (2026-12-19: 0.94 GB of commit room with 1.5 GB available).
        // File pages charge no commit (a loaded file's only once written, 535): taken into the
        // available figure, a commit-tight machine with free memory read as "high", and the
        // write-behind released and paused for memory its passes cannot give back.
        cached_commit_room_ = std::min<uint64_t>(statex.ullAvailPhys, statex.ullAvailPageFile);
    } else {
        // Fallback if API fails (unlikely)
        cached_available_ram_ = 1024 * 1024 * 1024; // Assume 1GB free
        cached_commit_room_ = cached_available_ram_.load();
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
    cached_commit_room_ = cached_available_ram_.load();
#else
    // Linux: sysinfo().freeram reports MemFree, which excludes reclaimable page
    // cache and reads artificially low right after a build (most RAM sits in
    // cache), causing the budget's placement to wrongly route small and
    // bit-matrix operations to disk/streaming. Use MemAvailable from
    // /proc/meminfo (the kernel's "memory available without swapping" estimate)
    // instead. Fall back to sysinfo() if /proc/meminfo is unavailable.
    const std::string meminfo = text_of("/proc/meminfo");
    uint64_t mem_available = figure(meminfo, "MemAvailable:") * 1024, mem_total = figure(meminfo, "MemTotal:") * 1024;
    const bool from_meminfo = mem_available != 0;
    if (mem_available == 0) {
        struct sysinfo info;
        if (sysinfo(&info) == 0) {
            mem_total = (uint64_t)info.totalram * info.mem_unit;
            mem_available = (uint64_t)info.freeram * info.mem_unit;
        } else {
            mem_available = 1024 * 1024 * 1024; // Assume 1GB free
        }
    }
    // PyCauset's own resident file pages (statm's shared pages) are outside the figure, as on
    // Windows (get_available_system_ram): MemAvailable counts the whole file cache as available,
    // and a cgroup's room its clean part, so they are taken off (from the cgroup's at most
    // that clean part: dirty pages are in its usage already).
    const uint64_t own_files = own_pages().files;
    if (from_meminfo) mem_available -= std::min(mem_available, own_files);  // (sysinfo's free RAM has no cache)
    if (const auto cg = read_cgroup_memory()) {
        // The cgroup's room (limit minus working set).
        mem_total = mem_total ? std::min(mem_total, cg->limit) : cg->limit;
        // Its own pages are in the usage once: the dirty ones stay there (not reclaimable), the
        // clean ones go back in (the cgroup's dirty pages taken as its own: they are written by
        // PyCauset; counted again, a file just written showed no room, bug catalog 688). Dirty
        // pages that are not ours (a pwrite result, another process's writes) shrink own_clean,
        // so the room can be overstated by up to them while our clean mapped pages are resident;
        // those are clean and file-backed, so the cost is refaults, not an OOM kill.
        const uint64_t own_clean = own_files - std::min(own_files, cg->unclean);
        const uint64_t used = cg->usage + std::min(cg->reclaimable, own_clean);
        mem_available = std::min(mem_available, cg->limit > used ? cg->limit - used : uint64_t{0});
    }
    if (mem_total != 0) cached_total_ram_ = mem_total;
    cached_available_ram_ = mem_available;
    cached_commit_room_ = mem_available;
#endif
}

namespace {
#ifdef _WIN32
// PROCESS_MEMORY_COUNTERS_EX2 (Windows 10 20348 and later), laid out here as older SDKs lack it;
// an older Windows fills only the EX part (PrivateWorkingSetSize stays 0).
struct Counters2 {
    PROCESS_MEMORY_COUNTERS_EX ex;
    SIZE_T PrivateWorkingSetSize;
    ULONG64 SharedCommitUsage;
};
bool read_counters(Counters2& pmc) {
    return GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc) ||
           GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc.ex), sizeof pmc.ex);
}
#endif
}  // namespace

ProcessPrivate read_process_private() {
    ProcessPrivate p;
#ifdef _WIN32
    Counters2 pmc{};
    if (read_counters(pmc)) {
        p.committed = pmc.ex.PrivateUsage;
        p.resident = pmc.PrivateWorkingSetSize != 0 ? pmc.PrivateWorkingSetSize : pmc.ex.PrivateUsage;
    }
#elif !defined(__APPLE__)
    // One read, no parsing of /proc/self/status: the account's sampler reads it every few milliseconds during a call.
    p.committed = p.resident = own_pages().anonymous;
#endif
    return p;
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
// fork: the readings are taken under `m`, which a parent's thread holds across the reads of
// /proc and the cgroup's files; a fork in that time left the child's first plan waiting forever
// for it (test_blas_turns' fork case under AddressSanitizer, where the reads are slow: the child's
// det in account()). The child starts from a new state, made at its first use and not in the fork
// handler, which may not allocate under AddressSanitizer (WriteBehind.cpp's state, the same way).
// The old state is left as it is.
std::atomic<bool> g_pressure_forked{false};
PressureState& pressure_state() {
    static PressureState* s = [] {
#ifndef _WIN32
        pthread_atfork(nullptr, nullptr, [] { g_pressure_forked.store(true, std::memory_order_relaxed); });
#endif
        return new PressureState();
    }();
    if (g_pressure_forked.load(std::memory_order_relaxed)) [[unlikely]] {
        g_pressure_forked.store(false, std::memory_order_relaxed);
        s = new PressureState();
        g_stats_ns.store(0, std::memory_order_relaxed);  // (the system's figures read afresh too)
    }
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

void MemoryGovernor::forget_reading() const {
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    st.have = false;
    // The system's figures too: read within 20 ms of a call that had the operand's pages resident,
    // they still counted them after give_back had released them (cholesky after slogdet in a
    // 1.5 GB cgroup refused with 679 MB "free", 1.3 GB free 2 s later: catalog 723).
    g_stats_ns.store(0, std::memory_order_relaxed);
}

void MemoryGovernor::set_pressure_override(int level) {
    // The cached reading goes too: within its 50 ms the old level was still reported, so a
    // test's placement right after setting "high" went by the machine's level (CI, a fast runner).
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    pressure_override_.store(level);
    st.have = false;
    if (level >= 0) last_level_.store(std::min(level, 2), std::memory_order_relaxed);
}

void MemoryGovernor::set_available_override(uint64_t bytes) {
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    available_override_.store(bytes);
    st.have = false;  // (as set_pressure_override: the cached reading goes)
}

void MemoryGovernor::set_file_pages_override(uint64_t bytes) {
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    file_pages_override_.store(bytes);
    st.have = false;
}

PressureReading MemoryGovernor::read_pressure() const {
    PressureState& st = pressure_state();
    std::lock_guard<std::mutex> lk(st.m);
    const auto now = std::chrono::steady_clock::now();
    if (st.have && now - st.last < std::chrono::milliseconds(50)) return st.reading;
    const double dt = st.have ? std::chrono::duration<double>(now - st.last).count() : 0.0;
    st.last = now;
    PressureReading r;
    r.total = get_total_system_ram();
    r.available = get_available_system_ram();
    r.commit_room = get_commit_room();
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
    // The resident set as on Linux: the private working set (PROCESS_MEMORY_COUNTERS_EX2, Windows
    // 10 20348 and later; laid out here, as older SDKs lack it), the rest of the working set the
    // process's resident file pages. The private commit (PrivateUsage) is not resident memory: it
    // counts committed pages never touched, and the working set above it read 0 with 128 MB of a
    // mapped file resident. An older Windows, which fills only the EX part, keeps the commit
    // and no file figure (the write-behind then counts its mappings whole, as before 521).
    Counters2 pmc{};
    if (read_counters(pmc)) {
        if (pmc.PrivateWorkingSetSize != 0) {
            r.process_private = pmc.PrivateWorkingSetSize;
            r.process_file_resident = pmc.ex.WorkingSetSize - std::min<uint64_t>(pmc.ex.WorkingSetSize, pmc.PrivateWorkingSetSize);
        } else {
            r.process_private = pmc.ex.PrivateUsage;
        }
    }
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
    const std::string meminfo = text_of("/proc/meminfo");
    r.system_dirty = (figure(meminfo, "Dirty:") + figure(meminfo, "Writeback:")) * 1024;
    const OwnPages own = own_pages();
    r.process_private = own.anonymous;
    r.process_file_resident = own.files;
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
    if (const uint64_t o = file_pages_override_.load(std::memory_order_relaxed)) r.process_file_resident = o;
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
    if (const uint64_t o = available_override_.load(std::memory_order_relaxed)) return o;
    refresh_system_stats();
    return cached_available_ram_;
}

uint64_t MemoryGovernor::get_commit_room() const {
    if (const uint64_t o = available_override_.load(std::memory_order_relaxed)) return o;
    refresh_system_stats();
    return cached_commit_room_;
}

uint64_t MemoryGovernor::get_safety_margin() const {
    return safety_margin_;
}

void MemoryGovernor::set_safety_margin(uint64_t bytes) {
    safety_margin_ = bytes;
}

} // namespace core
} // namespace pycauset
