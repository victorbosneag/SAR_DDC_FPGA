//
// Created by victorbosneag on 12/9/26.
//

#ifndef SAR_DDC_FPGA_ENTROPYENCODECORE_HPP
#define SAR_DDC_FPGA_ENTROPYENCODECORE_HPP

#include <cstddef>
#include <cstdint>
#include <string>

#include "EntropyEncodeDriver.hpp"

namespace hls_kernel {
    class EntropyEncodeCore {
    public:
        explicit EntropyEncodeCore(const std::string& uio_name);
        ~EntropyEncodeCore() = default;
        EntropyEncodeCore(const EntropyEncodeCore&) = delete;
        EntropyEncodeCore& operator=(const EntropyEncodeCore&) = delete;
        uint32_t operator()(DMABuffer& in_dma, DMABuffer& out_dma, size_t in_off, size_t out_off,
                            size_t out_cap_bytes, int H, int W);
    private:
        EntropyEncodeDriver drv;
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_ENTROPYENCODECORE_HPP
