//
// Created by victorbosneag on 12/9/26.
//

#ifndef SAR_DDC_FPGA_ENTROPYENCODEDRIVER_HPP
#define SAR_DDC_FPGA_ENTROPYENCODEDRIVER_HPP

#include <cstdint>
#include <string>

#include "DMABuffer.hpp"
#include "xhls_entropy_encode.h"

namespace hls_kernel {
    constexpr const char* ENTROPY_UIO_NAME = "entropy_encode";

    class EntropyEncodeDriver {
    public:
        explicit EntropyEncodeDriver(const std::string& uio_name);
        ~EntropyEncodeDriver() { XHls_entropy_encode_Release(&ip_); }
        EntropyEncodeDriver(const EntropyEncodeDriver&) = delete;
        EntropyEncodeDriver& operator=(const EntropyEncodeDriver&) = delete;
        void configure(const DMABuffer& in, const DMABuffer& out,
            uint32_t in_off, uint32_t out_off, uint32_t h, uint32_t w);
        void start();
        void wait();
        void run() { start(); wait(); };
        uint32_t n_words();
    private:
        XHls_entropy_encode ip_{};
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_ENTROPYENCODEDRIVER_HPP
