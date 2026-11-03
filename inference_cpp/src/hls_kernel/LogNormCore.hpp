//
// Created by victorbosneag on 10/31/26.
//

#ifndef SAR_DDC_FPGA_LOGNORMCORE_HPP
#define SAR_DDC_FPGA_LOGNORMCORE_HPP
#include <string>

#include "LogNormDriver.hpp"

namespace hls_kernel {
    class LogNormCore {
    public:
        LogNormCore(const std::string& uio_name);
        ~LogNormCore() = default;
        LogNormCore(const LogNormCore&) = delete;
        LogNormCore& operator=(const LogNormCore&) = delete;
        void operator()(DMABuffer& in_dma, DMABuffer& out_dma, int in_off, int out_off, int H, int W);
    private:
        LogNormDriver drv;
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_LOGNORMCORE_HPP