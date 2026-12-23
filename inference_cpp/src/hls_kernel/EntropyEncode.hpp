//
// Created by victorbosneag on 12/14/26.
//

#ifndef SAR_DDC_FPGA_ENTROPYENCODE_HPP
#define SAR_DDC_FPGA_ENTROPYENCODE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <mutex>
#include <string>

#include "DMABuffer.hpp"
#include "EntropyEncodeCore.hpp"
#include "EntropyEncodeDriver.hpp"

namespace hls_kernel {

    constexpr const char* ENTROPY_IN_BUF_NAME = "entropy_encode_in";
    constexpr const char* ENTROPY_OUT_BUF_NAME = "entropy_encode_out";

    constexpr size_t ENTROPY_CHANNELS = 256;
    // Worst-case rANS output per latent value: one table symbol (<= 16 bits) + count + 2 nibbles
    constexpr size_t ENTROPY_MAX_BITS_PER_VALUE = 16 + 3 * 4;
    constexpr size_t ENTROPY_MAX_Q_BYTES = 65536;
    constexpr size_t ENTROPY_SLOT_ALIGN = 4096; // page-aligned slots: 4 KB AXI bursts never split, per-slot cache sync never touches a neighbour
    constexpr int ENTROPY_SLOT_CNT_MAX = 12;

    constexpr size_t entropy_q_bytes(int H, int W) {
        return static_cast<size_t>(H) * static_cast<size_t>(W) * ENTROPY_CHANNELS;
    }
    constexpr size_t entropy_max_out_bytes(int H, int W) {
        // + 4 words: the 2-word final state plus per-symbol rounding (< 3 bits over 65,536 values)
        const size_t max_words = entropy_q_bytes(H, W) * ENTROPY_MAX_BITS_PER_VALUE / 32 + 4;
        return (max_words + 3) / 4 * 16;
    }

    class EntropyEncode {
        struct SlotResource final : std::pmr::memory_resource {
            void* base = nullptr;
            size_t bytes = 0;
            void* do_allocate(std::size_t n, std::size_t) override { if (n > bytes) { throw std::bad_alloc{}; } return base; };
            void do_deallocate(void *, std::size_t, std::size_t) override {};
            bool do_is_equal(const memory_resource &other) const noexcept override { return this == &other; };
            void set(void* set_base, size_t set_bytes) { base = set_base; bytes = set_bytes; }
        };

    public:
        EntropyEncode(const std::string& uio_name, const std::string& in_buf_name,
                      const std::string& out_buf_name, int H, int W);
        ~EntropyEncode() = default;
        EntropyEncode(const EntropyEncode&) = delete;
        EntropyEncode& operator=(const EntropyEncode&) = delete;

        size_t operator()(const int8_t* q, int H, int W, uint32_t* out_words, size_t out_cap_words);
        uint32_t run(int H, int W, int slot = 0);
        void read_stream(int slot, uint32_t n_words, uint32_t* out_words) const;

        const DMABuffer* get_in_buf() const { return &in_dma; }
        const DMABuffer* get_out_buf() const { return &out_dma; }
        int slot_count() const { return slot_cnt_; }
        void check_slot(int slot_nr) const;

        std::pmr::memory_resource& in_resource(int slot) { check_slot(slot); return in_res_[slot]; }
        std::pmr::memory_resource& out_resource(int slot) { check_slot(slot); return out_res_[slot]; }

        void* in_slot(int slot){ check_slot(slot); return in_res_[slot].base; }
        void* out_slot(int slot) {check_slot(slot); return out_res_[slot].base; }
        size_t in_slot_bytes() const { return in_slot_bytes_; }
        size_t out_slot_bytes() const { return out_slot_bytes_; }
    private:
        std::array<SlotResource, ENTROPY_SLOT_CNT_MAX> in_res_, out_res_;

        std::mutex mtx;      // operator(): single-buffer copy path
        std::mutex ip_mtx_;  // serialises start/wait on the one HLS IP across threads (run())
        int H_max, W_max;
        size_t in_slot_bytes_, out_slot_bytes_;
        int slot_cnt_ = 0;
        EntropyEncodeCore core_;
        DMABuffer in_dma;
        DMABuffer out_dma;
    };
} // hls_kernel

#endif //SAR_DDC_FPGA_ENTROPYENCODE_HPP
