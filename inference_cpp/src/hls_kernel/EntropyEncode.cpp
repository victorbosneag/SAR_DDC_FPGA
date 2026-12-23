//
// Created by victorbosneag on 12/14/26.
//

#include "EntropyEncode.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace hls_kernel {
    namespace {
        constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
    }

    EntropyEncode::EntropyEncode(const std::string &uio_name, const std::string &in_buf_name,
                                 const std::string &out_buf_name, int H, int W)
        : H_max(H), W_max(W),
          in_slot_bytes_(0), out_slot_bytes_(0),
          core_(uio_name),
          in_dma(in_buf_name, SyncDirection::ToDevice),
          out_dma(out_buf_name, SyncDirection::FromDevice) {
        if (H <= 0 || W <= 0) {
            throw std::invalid_argument("EntropyEncode: H and W must be positive");
        }
        if (entropy_q_bytes(H, W) > ENTROPY_MAX_Q_BYTES) {
            throw std::invalid_argument(
                "EntropyEncode: latent " + std::to_string(H) + "x" + std::to_string(W) + "x256 exceeds the IP limit (" +
                std::to_string(ENTROPY_MAX_Q_BYTES) + " B)");
        }
        in_slot_bytes_ = align_up(entropy_q_bytes(H, W), ENTROPY_SLOT_ALIGN);
        out_slot_bytes_ = align_up(entropy_max_out_bytes(H, W), ENTROPY_SLOT_ALIGN);

        const size_t fit = std::min(in_dma.size() / in_slot_bytes_, out_dma.size() / out_slot_bytes_);
        if (fit == 0) {
            throw std::runtime_error(
                "DMA buffers smaller than one slot (in: " + std::to_string(in_dma.size()) + " B / " +
                std::to_string(in_slot_bytes_) + " B, out: " + std::to_string(out_dma.size()) + " B / " +
                std::to_string(out_slot_bytes_) + " B)");
        }
        slot_cnt_ = static_cast<int>(std::min<size_t>(fit, ENTROPY_SLOT_CNT_MAX));
        for (int slot = 0; slot < slot_cnt_; slot++) {
            in_res_[slot].set(static_cast<std::byte*>(in_dma.data()) + in_slot_bytes_ * slot, in_slot_bytes_);
            out_res_[slot].set(static_cast<std::byte*>(out_dma.data()) + out_slot_bytes_ * slot, out_slot_bytes_);
        }
    }

    void EntropyEncode::check_slot(int slot_nr) const {
        if (slot_nr < 0 || slot_nr >= slot_cnt_) {
            throw std::invalid_argument("Slot must be in range [0, " + std::to_string(slot_cnt_) + ")!");
        }
    }

    uint32_t EntropyEncode::run(int H, int W, int slot) {
        if (H <= 0 || W <= 0 || H > H_max || W > W_max) {
            throw std::invalid_argument(
                "Latent size mismatch (H: " + std::to_string(H) + " W: " + std::to_string(W) + ")");
        }
        check_slot(slot);
        std::lock_guard<std::mutex> lk(ip_mtx_);
        return core_(in_dma, out_dma, in_slot_bytes_ * slot, out_slot_bytes_ * slot, out_slot_bytes_, H, W);
    }

    void EntropyEncode::read_stream(int slot, uint32_t n_words, uint32_t* out_words) const {
        check_slot(slot);
        if (static_cast<size_t>(n_words) * sizeof(uint32_t) > out_slot_bytes_) {
            throw std::out_of_range("n_words exceeds the output slot");
        }
        const auto* src = reinterpret_cast<const uint32_t*>(
            static_cast<const std::byte*>(out_dma.data()) + out_slot_bytes_ * slot);
        std::reverse_copy(src, src + n_words, out_words);
    }

    size_t EntropyEncode::operator()(const int8_t *q, int H, int W, uint32_t *out_words, size_t out_cap_words) {
        std::lock_guard lock(mtx);
        if (H <= 0 || W <= 0 || H > H_max || W > W_max) {
            throw std::invalid_argument(
                "Latent size mismatch (H: " + std::to_string(H) + " W: " + std::to_string(W) + ")");
        }
        std::memcpy(in_dma.data(), q, entropy_q_bytes(H, W));
        const uint32_t n_words = run(H, W, 0);
        if (n_words > out_cap_words) {
            throw std::length_error("Bitstream of " + std::to_string(n_words) + " words exceeds output capacity " +
                                    std::to_string(out_cap_words));
        }
        read_stream(0, n_words, out_words);
        return n_words;
    }
} // hls_kernel
