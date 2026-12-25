#include <gtest/gtest.h>
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include <filesystem>
#include <fstream>
#include <vector>

using namespace pycauset::core;

class IOAcceleratorTest : public ::testing::Test {
protected:
    std::string temp_file;
    size_t file_size = 1024 * 1024; // 1MB

    void SetUp() override {
        temp_file = pycauset::make_unique_storage_file("io_test");
        // Create a dummy file with valid header
        std::ofstream out(temp_file, std::ios::binary);
        
        // Header: Magic(8) + Version(4) + Reserved(52) = 64 bytes
        const char magic[] = "PYCAUSET";
        out.write(magic, 8);
        uint32_t version = 1;
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));
        char reserved[52] = {0};
        out.write(reserved, 52);

        // Data
        std::vector<char> data(file_size, 0);
        out.write(data.data(), file_size);
        out.close();
    }

    void TearDown() override {
        if (std::filesystem::exists(temp_file)) {
            std::filesystem::remove(temp_file);
        }
    }
};

TEST_F(IOAcceleratorTest, PrefetchRecordsTraceAndIgnoresOutOfRange) {
    auto mapper = std::make_unique<MemoryMapper>(temp_file, file_size);
    IOAccelerator accelerator(mapper.get());

    // Prefetch start
    accelerator.prefetch(0, 4096);
    EXPECT_EQ(pycauset::debug_trace::get_last_io(), "io.prefetch");

    // Prefetch middle
    accelerator.prefetch(file_size / 2, 4096);

    // Prefetch end (clamped)
    accelerator.prefetch(file_size - 100, 200);

    // Prefetch invalid (ignored)
    accelerator.prefetch(file_size + 100, 100);
}

TEST_F(IOAcceleratorTest, DiscardRecordsTraceAndKeepsFileData) {
    auto mapper = std::make_unique<MemoryMapper>(temp_file, file_size);
    IOAccelerator accelerator(mapper.get());

    accelerator.discard(0, 4096);
    EXPECT_EQ(pycauset::debug_trace::get_last_io(), "io.discard");

    // A discarded file-backed range reads back from the file.
    const auto* data = static_cast<const unsigned char*>(mapper->get_data(PYCAUSET_READ));
    EXPECT_EQ(data[0], 0);
}
