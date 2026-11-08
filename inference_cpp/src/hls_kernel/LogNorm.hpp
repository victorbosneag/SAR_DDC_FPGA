//
// Created by victorbosneag on 10/26/26.
//

#ifndef SAR_DDC_FPGA_LOGNORM_HPP
#define SAR_DDC_FPGA_LOGNORM_HPP
#include <mutex>
#include <string>

#include "DMABuffer.hpp"
#include "LogNormCore.hpp"
#include "LogNormDriver.hpp"

namespace hls_kernel {

    constexpr const char* UIO_NAME = "lognorm";
    constexpr const char* IN_BUF_NAME = "log_norm_in";
    constexpr const char* OUT_BUF_NAME = "log_norm_out";

    class LogNorm {
    public:
        LogNorm(const std::string& uio_name, const std::string& in_buf_name,
                const std::string& out_buf_name, int H, int W);
        ~LogNorm() = default;
        LogNorm(const LogNorm&) = delete;
        LogNorm& operator=(const LogNorm&) = delete;
        void operator()(const float* in, float* out, int H, int W);
    private:
        std::mutex mtx;
        int H_max, W_max;
        LogNormCore log_norm_core_;
        DMABuffer in_dma;
        DMABuffer out_dma;
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_LOGNORM_HPP