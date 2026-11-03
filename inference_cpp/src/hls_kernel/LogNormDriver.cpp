//
// Created by victorbosneag on 10/25/26.
//

#include "LogNormDriver.hpp"

#include <stdexcept>

namespace hls_kernel {
    LogNormDriver::LogNormDriver(const std::string &uio_name) {
        if (XHls_log_norm_Initialize(&ip_, uio_name.c_str()) != XST_SUCCESS) {
            throw std::runtime_error("XHls_log_norm_Initialize failed: " + uio_name);
        }
    }
    void LogNormDriver::configure(const DMABuffer &in, const DMABuffer &out,
        const uint32_t in_off, const uint32_t out_off, uint32_t n) {
        XHls_log_norm_Set_in_patch(&ip_,  in.phys() + in_off);
        XHls_log_norm_Set_out_patch(&ip_, out.phys() + out_off);
        XHls_log_norm_Set_N(&ip_, n);
    }
    void LogNormDriver::start() {
        if (!XHls_log_norm_IsIdle(&ip_)) {
            throw std::runtime_error("Cannot start IP. IP is not idle!");
        }
        XHls_log_norm_Start(&ip_);
    }
    void LogNormDriver::wait() {
        while (!XHls_log_norm_IsDone(&ip_)){}
    }




}
