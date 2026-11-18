//
// Created by victorbosneag on 10/26/26.
//

#ifndef SAR_DDC_FPGA_LOGNORM_HPP
#define SAR_DDC_FPGA_LOGNORM_HPP
#include <array>
#include <cstddef>
#include <memory_resource>
#include <mutex>
#include <string>
#include <vector>

#include "DMABuffer.hpp"
#include "LogNormCore.hpp"
#include "LogNormDriver.hpp"

namespace hls_kernel {

    constexpr const char* UIO_NAME = "lognorm@a0000000";
    constexpr const char* IN_BUF_NAME = "log_norm_in";
    constexpr const char* OUT_BUF_NAME = "log_norm_out";


    constexpr int H_MAX_PATCH = 256;
    constexpr int W_MAX_PATCH = 256;
    constexpr int PATCH_SIZE = H_MAX_PATCH * W_MAX_PATCH * 2;
    constexpr int PATCH_BYTES = PATCH_SIZE * sizeof(float);
    constexpr int SLOT_CNT_MAX = 12;

    class LogNorm {

    struct SlotResource final : std::pmr::memory_resource {
        void* base;
        size_t bytes;
        void* do_allocate(std::size_t n, std::size_t) override { if (n > bytes){ throw std::bad_alloc{};} return base; };
        void do_deallocate(void *, std::size_t, std::size_t) override {};
        bool do_is_equal(const memory_resource &other) const noexcept override { return this == &other; };
        void set(void* set_base, size_t set_bytes){ base = set_base; bytes = set_bytes; }
    };

    public:
        LogNorm(const std::string& uio_name, const std::string& in_buf_name,
                const std::string& out_buf_name, int H, int W);
        ~LogNorm() = default;
        LogNorm(const LogNorm&) = delete;
        LogNorm& operator=(const LogNorm&) = delete;
        void operator()(const float* in, float* out, int H, int W);
        void run(int H, int W, int slot=0);
        const DMABuffer* get_in_buf() const { return &in_dma; }
        const DMABuffer* get_out_buf() const { return &out_dma; }
        static void check_slot(int slot_nr);

        std::pmr::memory_resource& in_resource(int slot) { check_slot(slot); return in_res_[slot]; }
        std::pmr::memory_resource& out_resource(int slot) { check_slot(slot); return out_res_[slot]; }
    private:
        std::array<SlotResource, SLOT_CNT_MAX> in_res_, out_res_;

        std::mutex mtx;      // operator(): single-buffer copy path
        std::mutex ip_mtx_;  // serialises start/wait on the one HLS IP across threads (run())
        int H_max, W_max;
        LogNormCore log_norm_core_;
        DMABuffer in_dma;
        DMABuffer out_dma;
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_LOGNORM_HPP