//
// Created by victorbosneag on 10/31/26.
//

#include "LogNormCore.hpp"

#include <limits>
#include <stdexcept>

namespace hls_kernel {
    namespace {
        constexpr int AXI_BEAT_BYTES = 16;
    }

    LogNormCore::LogNormCore(const std::string &uio_name) : drv(uio_name) {
    }

    void LogNormCore::operator()(DMABuffer& in_dma, DMABuffer& out_dma,
        int in_off, int out_off, const int H, const int W) {
        if (H <= 0 || W <= 0 || in_off < 0 || out_off < 0) {
            throw std::invalid_argument(
                "Invalid patch dims/offsets (H: " + std::to_string(H) + " W: " + std::to_string(W) +
                " in_off: " + std::to_string(in_off) + " out_off: " + std::to_string(out_off) + ")");
        }
        if (in_off % AXI_BEAT_BYTES != 0 || out_off % AXI_BEAT_BYTES != 0) {
            throw std::invalid_argument("Offsets must be 16-byte aligned (128-bit AXI port)");
        }
        if (in_dma.size() != out_dma.size()) {
            throw std::invalid_argument("Provided DMA buffers are not the same size!");
        }
        const size_t n_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * 2 * sizeof(float);
        if (n_bytes > std::numeric_limits<uint32_t>::max()) {
            throw std::out_of_range("Patch transfer of " + std::to_string(n_bytes) + " B exceeds 32-bit length");
        }
        if (static_cast<size_t>(in_off) + n_bytes > in_dma.size() ||
            static_cast<size_t>(out_off) + n_bytes > out_dma.size()) {
            throw std::out_of_range(
                "Patch of " + std::to_string(n_bytes) + " B at offset exceeds DMA buffer size");
        }
        const auto n = static_cast<uint32_t>(n_bytes);

        in_dma.sync_for_device(n, in_off);
        drv.configure(in_dma, out_dma, in_off, out_off, n / static_cast<uint32_t>(sizeof(float)));
        drv.run();
        out_dma.sync_for_cpu(n, out_off);
    }
} // hls_kernel