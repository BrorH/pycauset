#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <gtest/gtest.h>
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryGovernor.hpp"

using namespace pycauset::core;

class MemoryGovernorTest : public ::testing::Test {};

TEST_F(MemoryGovernorTest, SingletonInstance) {
    MemoryGovernor& gov1 = MemoryGovernor::instance();
    MemoryGovernor& gov2 = MemoryGovernor::instance();
    EXPECT_EQ(&gov1, &gov2);
}

TEST_F(MemoryGovernorTest, SystemStats) {
    MemoryGovernor& gov = MemoryGovernor::instance();
    uint64_t total = gov.get_total_system_ram();
    uint64_t avail = gov.get_available_system_ram();

    EXPECT_GT(total, 0);
    EXPECT_GT(avail, 0);
    EXPECT_LE(avail, total);
}

TEST_F(MemoryGovernorTest, PlaceInRam) {
    namespace b = pycauset::core::budget;
    EXPECT_TRUE(b::place_in_ram(1024));
    // An impossible amount (total RAM + 1 TB) goes to a file.
    const uint64_t impossible = MemoryGovernor::instance().get_total_system_ram() + (uint64_t{1} << 40);
    EXPECT_FALSE(b::place_in_ram(impossible));
    // The thread's request: files above it, small objects included; -1 lifts it.
    const int64_t before = b::set_thread_request(0);
    EXPECT_FALSE(b::place_in_ram(1024));
    b::set_thread_request(4096);
    EXPECT_TRUE(b::place_in_ram(1024));
    EXPECT_EQ(b::set_thread_request(before), 4096);
}

TEST_F(MemoryGovernorTest, TheLimitCapsTheRoom) {
    namespace b = pycauset::core::budget;
    const uint64_t before = b::limit();
    b::set_limit(1);  // below what the process already holds: no room
    EXPECT_LE(b::room(), 1u);  // (1 where the OS gives no private figure)
    EXPECT_FALSE(b::place_in_ram(uint64_t{2} << 20));
    EXPECT_TRUE(b::place_in_ram(1024));  // below 1 MiB: RAM whatever the room
    b::set_limit(before);
}

#ifdef __linux__
#include <unistd.h>
#include "pycauset/core/BufferPool.hpp"
#include <filesystem>
#include <fstream>

namespace {
void write_file(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p) << text;
}
}  // namespace

// The budget follows a cgroup limit (containers, Kubernetes, Slurm).
TEST(CgroupMemory, V2TightestLevelWins) {
    const auto root = std::filesystem::temp_directory_path() / ("pc_cg_v2_" + std::to_string(::getpid()));
    write_file(root / "self", "0::/job/step\n");
    write_file(root / "fs/job/memory.max", "1000000\n");  // parent: 1 MB, 600 KB used
    write_file(root / "fs/job/memory.current", "600000\n");
    write_file(root / "fs/job/memory.stat", "anon 500000\ninactive_file 100000\n");
    write_file(root / "fs/job/step/memory.max", "max\n");  // the leaf has no limit
    write_file(root / "fs/job/step/memory.current", "10\n");
    const auto cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->limit, 1000000u);
    EXPECT_EQ(cg->usage, 500000u);  // inactive page cache does not count
    std::filesystem::remove_all(root);
}

TEST(CgroupMemory, V1AndNoLimit) {
    const auto root = std::filesystem::temp_directory_path() / ("pc_cg_v1_" + std::to_string(::getpid()));
    write_file(root / "self", "12:cpu,cpuacct:/a\n9:memory:/a\n");
    write_file(root / "fs/memory/a/memory.limit_in_bytes", "2000000\n");
    write_file(root / "fs/memory/a/memory.usage_in_bytes", "500000\n");
    write_file(root / "fs/memory/memory.limit_in_bytes", "9223372036854771712\n");  // unlimited
    auto cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->limit, 2000000u);
    EXPECT_EQ(cg->usage, 500000u);
    write_file(root / "self2", "0::/\n");
    EXPECT_FALSE(pycauset::core::read_cgroup_memory((root / "self2").string(), (root / "fs").string()).has_value());
    std::filesystem::remove_all(root);
}

// Two limited levels: the one with less room wins, whichever is nearer the process (a mutation
// that kept the loosest level passed the tests above, which had one limit each).
TEST(CgroupMemory, TightestOfTwoLimitedLevels) {
    const auto root = std::filesystem::temp_directory_path() / ("pc_cg_two_" + std::to_string(::getpid()));
    write_file(root / "self", "0::/job/step\n");
    write_file(root / "fs/job/memory.max", "1000000\n");  // parent: 100 KB of room
    write_file(root / "fs/job/memory.current", "900000\n");
    write_file(root / "fs/job/step/memory.max", "5000000\n");  // leaf: 4 MB of room
    write_file(root / "fs/job/step/memory.current", "1000000\n");
    auto cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->limit, 1000000u);
    EXPECT_EQ(cg->usage, 900000u);
    // And the other way round: the leaf tighter.
    write_file(root / "fs/job/memory.current", "0\n");
    write_file(root / "fs/job/step/memory.current", "4990000\n");
    cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->limit, 5000000u);
    std::filesystem::remove_all(root);
}

// cgroup v1: the hierarchical "total_inactive_file" is the page cache to discount, not the
// cgroup's own "inactive_file" (listed first in memory.stat).
TEST(CgroupMemory, V1DiscountsTheHierarchicalInactiveCache) {
    const auto root = std::filesystem::temp_directory_path() / ("pc_cg_v1s_" + std::to_string(::getpid()));
    write_file(root / "self", "9:memory:/a\n");
    write_file(root / "fs/memory/a/memory.limit_in_bytes", "2000000\n");
    write_file(root / "fs/memory/a/memory.usage_in_bytes", "500000\n");
    write_file(root / "fs/memory/a/memory.stat", "cache 1\ninactive_file 7\ntotal_cache 1\ntotal_inactive_file 100000\n");
    const auto cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->usage, 400000u);
    std::filesystem::remove_all(root);
}

// A file just written or read sits on the active list: its clean pages are room too, its dirty
// and under-writeback pages are not (bug catalog 688: counted as used, the call after making A
// was refused with "about 0 bytes is free", and its rerun went through).
TEST(CgroupMemory, CleanActiveCacheIsRoomDirtyIsNot) {
    const auto root = std::filesystem::temp_directory_path() / ("pc_cg_act_" + std::to_string(::getpid()));
    write_file(root / "self", "0::/job\n9:memory:/a\n");
    write_file(root / "fs/job/memory.max", "10000000\n");
    write_file(root / "fs/job/memory.current", "9000000\n");
    write_file(root / "fs/job/memory.stat",
               "anon 1000000\nfile 8000000\nactive_anon 1\nactive_file 5000000\ninactive_file 3000000\n"
               "file_dirty 1500000\nfile_writeback 500000\n");
    auto cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->usage, 3000000u);        // 9 MB less the 6 MB of clean file pages
    EXPECT_EQ(cg->reclaimable, 6000000u);
    // v1: the hierarchical totals, not the cgroup's own lines.
    write_file(root / "self", "9:memory:/a\n");
    write_file(root / "fs/memory/a/memory.limit_in_bytes", "10000000\n");
    write_file(root / "fs/memory/a/memory.usage_in_bytes", "9000000\n");
    write_file(root / "fs/memory/a/memory.stat",
               "active_file 1\ninactive_file 1\ndirty 1\ntotal_active_file 4000000\ntotal_inactive_file 2000000\n"
               "total_dirty 1000000\ntotal_writeback 0\n");
    cg = pycauset::core::read_cgroup_memory((root / "self").string(), (root / "fs").string());
    ASSERT_TRUE(cg.has_value());
    EXPECT_EQ(cg->usage, 4000000u);
    std::filesystem::remove_all(root);
}

// The OS's pressure signal (MEMORY_SAFETY.md 3.1): the PSI file's totals, and no PSI.
TEST(MemoryPressure, PsiTotalsParsed) {
    const auto root = std::filesystem::temp_directory_path() / ("pc_psi_" + std::to_string(::getpid()));
    write_file(root / "memory.pressure",
               "some avg10=1.50 avg60=0.20 avg300=0.00 total=123456\nfull avg10=0.80 avg60=0.10 avg300=0.00 total=7890\n");
    uint64_t some = 0, full = 0;
    EXPECT_TRUE(pycauset::core::read_psi_totals((root / "memory.pressure").string(), some, full));
    EXPECT_EQ(some, 123456u);
    EXPECT_EQ(full, 7890u);
    EXPECT_FALSE(pycauset::core::read_psi_totals((root / "missing").string(), some, full));
    write_file(root / "some_only", "some avg10=0.00 avg60=0.00 avg300=0.00 total=5\n");
    EXPECT_FALSE(pycauset::core::read_psi_totals((root / "some_only").string(), some, full));
    std::filesystem::remove_all(root);
}
#endif

// The memory budget (core/MemoryBudget.hpp): a claim is counted while it lives, a claim above
// the room refuses before anything is allocated, and placement sees the claims.
#include "pycauset/core/Errors.hpp"

TEST(MemoryBudget, ClaimsAreCountedWhileTheyLive) {
    namespace b = pycauset::core::budget;
    const uint64_t before = b::claimed();
    {
        const b::Claim c(0, uint64_t{1} << 20, "test");
        EXPECT_LE(c.bytes(), uint64_t{1} << 20);
        EXPECT_EQ(b::claimed(), before + c.bytes());
    }
    EXPECT_EQ(b::claimed(), before);
}

TEST(MemoryBudget, AClaimAboveTheRoomRefuses) {
    namespace b = pycauset::core::budget;
    const uint64_t impossible = MemoryGovernor::instance().get_total_system_ram() + (uint64_t{1} << 40);
    EXPECT_THROW(b::Claim(impossible, impossible, "test"), pycauset::storage_error);
    EXPECT_FALSE(b::fits(impossible));
    EXPECT_FALSE(b::fits(impossible, b::Margin::half));
    EXPECT_TRUE(b::fits(1024, b::Margin::half));
}

TEST(MemoryBudget, PlacementSeesTheClaims) {
    namespace b = pycauset::core::budget;
    // The claims are the question, not the machine's pressure: under "high" (a CI runner after
    // the build) a placement past 64 MB is refused whatever the claims.
    MemoryGovernor& g = MemoryGovernor::instance();
    g.set_pressure_override(0);
    struct Restore { MemoryGovernor& g; ~Restore() { g.set_pressure_override(-1); } } restore{g};
    const uint64_t room = b::room();
    if (room < (uint64_t{64} << 20)) GTEST_SKIP() << "too little free memory";
    const uint64_t probe = room / 4;
    ASSERT_TRUE(b::place_in_ram(probe));
    const b::Claim c(room - probe / 2, room - probe / 2, "test");  // leaves less than probe
    EXPECT_FALSE(b::place_in_ram(probe));
}

// A running call's buffers are counted once under a limit: as the claim until the call takes
// them from the pool, then as the process's private memory (counted twice, an LU under an
// 800 MB limit left its files no room, and the write-behind dropped its operand's pages at
// every pass: 106k page faults a call against 25k).
TEST(MemoryBudget, AClaimsTakenBuffersAreCountedOnce) {
    namespace b = pycauset::core::budget;
    MemoryGovernor& g = MemoryGovernor::instance();
    g.set_pressure_override(0);
    const uint64_t mb = uint64_t{1} << 20, bytes = 64 * mb;
    if (b::room() < 4 * bytes) {
        g.set_pressure_override(-1);
        GTEST_SKIP() << "too little free memory";
    }
    const uint64_t before = b::limit();
    std::this_thread::sleep_for(std::chrono::milliseconds(60));  // a fresh reading of the process
    b::set_limit(g.read_pressure().process_private + 512 * mb);
    {
        const b::Claim c(bytes, bytes, "test");
        const uint64_t claimed_room = b::room();
        void* p = pycauset::core::pool_acquire(bytes, false);
        ASSERT_NE(p, nullptr);
        std::memset(p, 1, bytes);  // resident: in the private memory now
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        EXPECT_GT(b::room() + bytes / 2, claimed_room);  // not 64 MB less again
        pycauset::core::pool_release(p, bytes);
    }
    b::set_limit(before);
    g.set_pressure_override(-1);
}

// keep_resident leaves out a claim made for the range's own pages (a plan's RAM route over a
// file: matvec_cost), and counts any other claim against them (a 128 MB file in a 346 MB
// container was let go at every pass while its own route's claim was counted).
TEST(MemoryBudget, AClaimForTheRangeIsNotCountedAgainstKeepingIt) {
    namespace b = pycauset::core::budget;
    MemoryGovernor& g = MemoryGovernor::instance();
    const uint64_t mb = uint64_t{1} << 20, want = 64 * mb, bytes = 128 * mb;
    if (b::room() < 4 * want) GTEST_SKIP() << "too little free memory";
    const std::unique_ptr<char[]> range(new char[bytes]);  // (untouched: none of it resident)
    g.set_available_override(g.get_safety_margin() + want + 32 * mb);  // room for part of the range
    uint64_t other = 0, own = 0;
    {
        const b::Claim c(want, want, "test");
        other = b::keep_resident(range.get(), bytes, 0);
    }
    {
        const b::Claim c(want, want, "test", b::Pages{range.get(), bytes});
        own = b::keep_resident(range.get(), bytes, 0);
    }
    g.set_available_override(0);
    EXPECT_LT(own, bytes);
    EXPECT_GE(own, other + want - mb);
}

#ifndef _WIN32
// Another file's held pages already in memory (the write-behind's resident part, Windows) are
// outside the available figure: they are not counted against keeping a range again. Counted
// twice, a range read after a large file was written was kept in a part smaller by that file's
// hold, as room() refused every call past the memory after it (bug catalog 638).
TEST(MemoryBudget, AnotherFilesHeldPagesInMemoryAreNotCountedAgainstKeepingARange) {
    namespace b = pycauset::core::budget;
    MemoryGovernor& g = MemoryGovernor::instance();
    const uint64_t mb = uint64_t{1} << 20, bytes = 128 * mb, held = 64 * mb;
    if (b::room() < 4 * bytes) GTEST_SKIP() << "too little free memory";
    FILE* f = std::tmpfile();
    ASSERT_NE(f, nullptr);
    ASSERT_EQ(ftruncate(fileno(f), static_cast<off_t>(held)), 0);
    void* x = mmap(nullptr, held, PROT_READ | PROT_WRITE, MAP_SHARED, fileno(f), 0);
    ASSERT_NE(x, MAP_FAILED);
    std::memset(x, 1, held);  // the held file's pages, in memory
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // (past the kept reading's 50 ms)
    const std::unique_ptr<char[]> range(new char[bytes]);  // (untouched: none of it resident)
    g.set_available_override(g.get_safety_margin() + b::claimed() + 96 * mb);  // room for part of it
    const uint64_t before = b::held(b::Held::resident);
    b::hold(b::Held::resident, 0);
    const uint64_t without = b::keep_resident(range.get(), bytes, 0);
    b::hold(b::Held::resident, held);
    const uint64_t with = b::keep_resident(range.get(), bytes, 0);
    b::hold(b::Held::resident, before);
    g.set_available_override(0);
    munmap(x, held);
    std::fclose(f);
    EXPECT_LT(without, bytes);
    EXPECT_GE(with + 8 * mb, without);  // (the old rule: 64 MB less)
}
#endif

// A range that fits whole is kept whole: the pages in flight are its own.
TEST(MemoryBudget, ARangeThatFitsIsKeptWhole) {
    namespace b = pycauset::core::budget;
    MemoryGovernor& g = MemoryGovernor::instance();
    const uint64_t mb = uint64_t{1} << 20, bytes = 64 * mb;
    if (b::room() < 4 * bytes) GTEST_SKIP() << "too little free memory";
    const std::unique_ptr<char[]> range(new char[bytes]);
    g.set_available_override(g.get_safety_margin() + b::claimed() + bytes + 16 * mb);
    const uint64_t keep = b::keep_resident(range.get(), bytes, 128 * mb);
    g.set_available_override(0);
    EXPECT_EQ(keep, bytes);
}
