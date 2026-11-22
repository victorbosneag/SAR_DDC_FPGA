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
          log_norm_core_(uio_name),
          in_dma(in_buf_name, SyncDirection::ToDevice),
          out_dma(out_buf_name, SyncDirection::FromDevice) {
        if (H <= 0 || W <= 0) {
            throw std::invalid_argument("LogNorm: H and W must be positive");
        }
        const size_t bytes = PATCH_BYTES * SLOT_CNT_MAX;
        if (in_dma.size() < bytes || out_dma.size() < bytes) {
            throw std::runtime_error(
                "DMA buffer smaller than a patch (H: " + std::to_string(H) +" W: " + std::to_string(W) + ")");
        }
        for (int slot = 0; slot < SLOT_CNT_MAX; slot++) {
            const size_t mem_offset = static_cast<size_t>(PATCH_BYTES) * slot;
            in_res_[slot].set(static_cast<std::byte*>(in_dma.data()) + mem_offset, PATCH_BYTES);
            out_res_[slot].set(static_cast<std::byte*>(out_dma.data()) + mem_offset, PATCH_BYTES);
        }
    }

    void LogNorm::check_slot(int slot_nr) {
        if (slot_nr < 0 || slot_nr >= SLOT_CNT_MAX) {
            throw std::invalid_argument("Slot must be in range [0, " + std::to_string(SLOT_CNT_MAX) + ")!");
        }
    }


    void LogNorm::run(int H, int W, int slot) {
        if (H <= 0 || W <= 0 || H > H_max || W > W_max) {
            throw std::invalid_argument(
                "Patch size mismatch (H: " + std::to_string(H) + " W: " + std::to_string(W) + ")");
        }
        check_slot(slot);
        std::lock_guard<std::mutex> lk(ip_mtx_);
        log_norm_core_(in_dma, out_dma,slot * PATCH_BYTES, slot * PATCH_BYTES, H, W);
    }

    void LogNorm::operator()(const float *in, float *out, int H, int W) {
        const auto n = static_cast<uint32_t>(H) * static_cast<uint32_t>(W) * 2;
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);

        std::lock_guard lock(mtx);
        std::memcpy(in_dma.data(), in, bytes);
        run(H, W);
        std::memcpy(out, out_dma.data(), bytes);
    }

} // hls_kernel
