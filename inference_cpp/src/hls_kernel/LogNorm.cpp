//
// Created by victorbosneag on 10/26/26.
//

#include "LogNorm.hpp"

#include <cstring>
#include <stdexcept>

namespace hls_kernel {
    LogNorm::LogNorm(const std::string &uio_name, const std::string &in_buf_name,
                     const std::string &out_buf_name, int H, int W)
        : H_max(H), W_max(W),
          drv(uio_name),
          in_dma(in_buf_name, SyncDirection::ToDevice),
          out_dma(out_buf_name, SyncDirection::FromDevice) {
        if (H <= 0 || W <= 0) {
            throw std::invalid_argument("LogNorm: H and W must be positive");
        }
        const size_t bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 2 * sizeof(float);
        if (in_dma.size() < bytes || out_dma.size() < bytes) {
            throw std::runtime_error(
                "DMA buffer smaller than a patch (H: " + std::to_string(H) +" W: " + std::to_string(W) + ")");
        }
    }

    void LogNorm::operator()(const float *in, float *out, int H, int W) {
        if (H <= 0 || W <= 0 || H > H_max || W > W_max) {
            throw std::invalid_argument(
                "Patch size mismatch (H: " + std::to_string(H) + " W: " + std::to_string(W) + ")");
        }
        const auto n = static_cast<uint32_t>(H) * static_cast<uint32_t>(W) * 2;
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);

        std::lock_guard lock(mtx);
        std::memcpy(in_dma.data(), in, bytes);
        in_dma.sync_for_device();
        drv.configure(in_dma, out_dma, n);
        drv.run();
        out_dma.sync_for_cpu();
        std::memcpy(out, out_dma.data(), bytes);
    }

} // hls_kernel
