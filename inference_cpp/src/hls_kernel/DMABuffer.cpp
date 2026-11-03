//
// Created by victorbosneag on 10/25/26.
//

#include "DMABuffer.hpp"

#include <complex>
#include <fcntl.h>
#include <fstream>
#include <ios>
#include <unistd.h>
#include <sys/mman.h>

namespace hls_kernel {
    DMABuffer::DMABuffer(const std::string &buf_name, SyncDirection sync_direction) {
        std::string base_path = "/sys/class/u-dma-buf/" + buf_name + "/";

        buf_name_ = buf_name;
        base_path_ = base_path;

        std::ifstream(base_path + "phys_addr") >> std::hex >> phys_addr;
        std::ifstream(base_path + "size") >> size_;
        fd = open(("/dev/" + buf_name).c_str(), O_RDWR);
        if (fd < 0) {
            throw std::runtime_error("Failed to open buffer " + buf_name);
        }
        virtual_addr = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (virtual_addr == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("Failed to map buffer " + buf_name);
        }
        close(fd);
        fd = -1;

        sync_offset_file_.open(base_path + "sync_offset");
        sync_size_file_.open(base_path + "sync_size");
        if (!sync_offset_file_ || !sync_size_file_) {
            munmap(virtual_addr, size_);
            throw std::runtime_error("Failed to open sync_offset/sync_size for " + buf_name);
        }

        set_sync_offset(0);
        set_sync_size(size_);
        set_sync_direction(sync_direction);

    }
    void DMABuffer::set_sync_direction(SyncDirection direction) {
        std::ofstream(base_path_ + "sync_direction") << static_cast<int>(direction) << std::flush;
        sync_direction_ = direction;
    }
    void DMABuffer::write_sysfs_value(std::ofstream &file, size_t value, const char *attr) {
        file.seekp(0);
        file << value << std::flush;
        if (!file) {
            throw std::runtime_error("Failed to write " + std::string(attr) + " of " + buf_name_);
        }
    }
    void DMABuffer::set_sync_size(size_t size) {
        if (size == sync_size_) return;
        write_sysfs_value(sync_size_file_, size, "sync_size");
        sync_size_ = size;
    }
    void DMABuffer::set_sync_offset(size_t offset) {
        if (offset == sync_offset_) return;
        write_sysfs_value(sync_offset_file_, offset, "sync_offset");
        sync_offset_ = offset;
    }

    void DMABuffer::sync_for_device(size_t sync_size, size_t sync_offset) {
        if (sync_offset + sync_size > size_) {
            throw std::logic_error("Sync range out of bounds!");
        }
        set_sync_size(sync_size);
        set_sync_offset(sync_offset);
        sync_for_device();
    }
    void DMABuffer::sync_for_cpu(size_t sync_size, size_t sync_offset) {
        if (sync_offset + sync_size > size_) {
            throw std::logic_error("Sync range out of bounds!");
        }
        set_sync_size(sync_size);
        set_sync_offset(sync_offset);
        sync_for_cpu();
    }
    void DMABuffer::sync_for_device() {
        if (sync_direction_ == SyncDirection::FromDevice) {
            throw std::logic_error("Sync for device on a FromDevice buffer");
        }
        std::ofstream(base_path_ + "sync_for_device") << 1 << std::flush;
    }
    void DMABuffer::sync_for_cpu() {
        if (sync_direction_ == SyncDirection::ToDevice) {
            throw std::logic_error("Sync for CPU on a ToDevice buffer");
        }
        std::ofstream(base_path_ + "sync_for_cpu") << 1 << std::flush;
    }

    DMABuffer::~DMABuffer() {
        if (virtual_addr && virtual_addr != MAP_FAILED) {
            munmap(virtual_addr, size_);
        }
    }


} // hls_kernel