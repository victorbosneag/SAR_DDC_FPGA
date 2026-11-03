//
// Created by victorbosneag on 10/25/26.
//

#ifndef SAR_DDC_FPGA_LOGNORMDRIVER_HPP
#define SAR_DDC_FPGA_LOGNORMDRIVER_HPP

#include <string>

#include "DMABuffer.hpp"
#include "xhls_log_norm.h"

namespace hls_kernel {
    class LogNormDriver {
    public:
        explicit LogNormDriver(const std::string& uio_name);
        ~LogNormDriver() { XHls_log_norm_Release(&ip_); }
        LogNormDriver(const LogNormDriver&) = delete;
        LogNormDriver& operator=(const LogNormDriver&) = delete;
        void configure(const DMABuffer& in, const DMABuffer& out, uint32_t in_off, uint32_t out_off, uint32_t n);
        void start();
        void wait();
        void run() { start(); wait(); };
    private:
        XHls_log_norm ip_{};
    };
}

#endif //SAR_DDC_FPGA_LOGNORMDRIVER_HPP