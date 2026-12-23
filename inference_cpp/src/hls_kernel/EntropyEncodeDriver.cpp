//
// Created by victorbosneag on 12/9/26.
//

#include "EntropyEncodeDriver.hpp"

#include <stdexcept>

namespace hls_kernel {
    EntropyEncodeDriver::EntropyEncodeDriver(const std::string &uio_name) {
        if (XHls_entropy_encode_Initialize(&ip_, uio_name.c_str()) != XST_SUCCESS) {
            throw std::runtime_error("XHls_entropy_encode_Initialize failed: " + uio_name);
        }
    }

    void EntropyEncodeDriver::configure(const DMABuffer &in, const DMABuffer &out,
        const uint32_t in_off, const uint32_t out_off, const uint32_t h, const uint32_t w) {
        XHls_entropy_encode_Set_q(&ip_, in.phys() + in_off);
        XHls_entropy_encode_Set_out_r(&ip_, out.phys() + out_off);
        XHls_entropy_encode_Set_H(&ip_, h);
        XHls_entropy_encode_Set_W(&ip_, w);
    }

    void EntropyEncodeDriver::start() {
        if (!XHls_entropy_encode_IsIdle(&ip_)) {
            throw std::runtime_error("Cannot start IP. IP is not idle!");
        }
        XHls_entropy_encode_Start(&ip_);
    }

    void EntropyEncodeDriver::wait() {
        while (!XHls_entropy_encode_IsDone(&ip_)) {}
    }

    uint32_t EntropyEncodeDriver::n_words() {
        if (!XHls_entropy_encode_Get_n_words_vld(&ip_)) {
            throw std::runtime_error("n_words register is not valid (IP has not completed a run)");
        }
        return XHls_entropy_encode_Get_n_words(&ip_);
    }
} // hls_kernel
