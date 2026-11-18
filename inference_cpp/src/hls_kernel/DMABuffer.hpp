//
// Created by victorbosneag on 10/25/26.
//

#ifndef SAR_DDC_FPGA_DMABUFFER_HPP
#define SAR_DDC_FPGA_DMABUFFER_HPP
#include <cstdint>
#include <fstream>
#include <string>

namespace hls_kernel {
    enum class SyncDirection : int {
        Bidirectional = 0,   // DMA_BIDIRECTIONAL
        ToDevice = 1,   // DMA_TO_DEVICE
        FromDevice = 2    // DMA_FROM_DEVICE
    };

    class DMABuffer {
    public:
        explicit DMABuffer(const std::string& buf_name, SyncDirection sync_direction);
        void set_sync_direction(SyncDirection sync_direction);
        void sync_for_device();
        void sync_for_cpu();
        void sync_for_device(size_t sync_size, size_t sync_offset);
        void sync_for_cpu(size_t sync_size, size_t sync_offset);
        ~DMABuffer();
        DMABuffer(const DMABuffer&) = delete;
        DMABuffer& operator=(const DMABuffer&) = delete;
        [[nodiscard]] uint64_t phys() const { return phys_addr; }
        [[nodiscard]] void* data() const { return virtual_addr; }
        [[nodiscard]] size_t size() const { return size_; }
        [[nodiscard]] DMABuffer* addr() const { return static_cast<DMABuffer *>(virtual_addr); }
    private:
        std::string buf_name_;
        std::string base_path_;
        uint64_t phys_addr = 0;
        size_t size_ = 0;
        SyncDirection sync_direction_ = SyncDirection::Bidirectional;
        void* virtual_addr = nullptr;
        int fd = -1;
        size_t sync_offset_ = SIZE_MAX;
        size_t sync_size_ = SIZE_MAX;
        std::ofstream sync_offset_file_;
        std::ofstream sync_size_file_;
        void write_sysfs_value(std::ofstream &file, size_t value, const char *attr);
        void set_sync_offset(size_t offset);
        void set_sync_size(size_t size);
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_DMABUFFER_HPP