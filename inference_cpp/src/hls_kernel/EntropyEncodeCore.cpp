//
// Created by victorbosneag on 12/9/26.
//

#include "EntropyEncodeCore.hpp"

#include <limits>
#include <stdexcept>

namespace hls_kernel {
    namespace {
        constexpr size_t AXI_BEAT_BYTES = 16;
        constexpr size_t SYNC_GRANULE = 64;
        constexpr size_t Q_CHANNELS = 256;
    }

    EntropyEncodeCore::EntropyEncodeCore(const std::string &uio_name) : drv(uio_name) {
    }

    uint32_t EntropyEncodeCore::operator()(DMABuffer& in_dma, DMABuffer& out_dma,
        const size_t in_off, const size_t out_off, const size_t out_cap_bytes, const int H, const int W) {
        if (H <= 0 || W <= 0) {
            throw std::invalid_argument(
                "Invalid latent dims (H: " + std::to_string(H) + " W: " + std::to_string(W) + ")");
        }
        if (in_off % AXI_BEAT_BYTES != 0 || out_off % AXI_BEAT_BYTES != 0) {
            throw std::invalid_argument("Offsets must be 16-byte aligned (128-bit AXI port)");
        }
        const size_t q_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * Q_CHANNELS;
        if (q_bytes % AXI_BEAT_BYTES != 0) {
            throw std::invalid_argument("q size is not a multiple of 16 B");
        }
        if (in_off > std::numeric_limits<uint32_t>::max() || out_off > std::numeric_limits<uint32_t>::max() ||
            q_bytes > std::numeric_limits<uint32_t>::max()) {
            throw std::out_of_range("Offset/transfer exceeds 32-bit range");
        }
        if (in_off + q_bytes > in_dma.size()) {
            throw std::out_of_range("q of " + std::to_string(q_bytes) + " B at offset exceeds input DMA buffer");
        }
        if (out_off + out_cap_bytes > out_dma.size()) {
            throw std::out_of_range("Output slot exceeds output DMA buffer");
        }

        in_dma.sync_for_device(q_bytes, in_off);
        drv.configure(in_dma, out_dma, static_cast<uint32_t>(in_off), static_cast<uint32_t>(out_off),
                      static_cast<uint32_t>(H), static_cast<uint32_t>(W));
        drv.run();

        const uint32_t n_words = drv.n_words();
        const size_t out_bytes = (static_cast<size_t>(n_words) * sizeof(uint32_t) + AXI_BEAT_BYTES - 1)
                                 / AXI_BEAT_BYTES * AXI_BEAT_BYTES;
        if (out_bytes > out_cap_bytes) {
            throw std::runtime_error("IP wrote " + std::to_string(out_bytes) + " B, slot holds only " +
                                     std::to_string(out_cap_bytes) + " B");
        }
        if (n_words > 0) {
            size_t sync_bytes = (out_bytes + SYNC_GRANULE - 1) / SYNC_GRANULE * SYNC_GRANULE;
            if (sync_bytes > out_cap_bytes) sync_bytes = out_cap_bytes;
            out_dma.sync_for_cpu(sync_bytes, out_off);
        }
        return n_words;
    }
} // hls_kernel
