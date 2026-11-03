//
// Created by victorbosneag on 10/31/26.
//

#include "LogNormCore.hpp"

#include <cstring>
#include <stdexcept>

namespace hls_kernel {
    LogNormCore::LogNormCore(const std::string &uio_name) : drv(uio_name) {
    }

    void LogNormCore::operator()(DMABuffer& in_dma, DMABuffer& out_dma, const int H, const int W) {
        if (auto max_size =  static_cast<int>(std::max(in_dma.size(), out_dma.size()));
            H <= 0 || W <= 0 || H > max_size || W > max_size) {
            throw std::invalid_argument(
                "Patch size mismatch (H: " + std::to_string(H) + " W: " + std::to_string(W) + ")");
        }
        if (in_dma.size() != out_dma.size()) {
            throw std::invalid_argument("Provided DMA buffers are not the same size!");
        }
        const auto n = static_cast<uint32_t>(H) * static_cast<uint32_t>(W) * 2;

        in_dma.sync_for_device();
        drv.configure(in_dma, out_dma, n);
        drv.run();
        out_dma.sync_for_cpu();
    }
} // hls_kernel