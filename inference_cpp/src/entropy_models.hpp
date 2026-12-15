/* entropy_models.hpp
 * C++ port of scripts/fpga/entropy_models_inference.py
 *
 * EntropyBottleneck and GaussianConditional use the pybind11-free rANS codec
 * (rans_interface_cxx.hpp) and load parameters from individual .npy files.
 *
 * Parameter files (loaded by load_params()):
 *   EntropyBottleneck:
 *     entropy_params/eb_quantized_cdf.npy   int32  (C, cdf_len_max)
 *     entropy_params/eb_cdf_length.npy      int32  (C,)
 *     entropy_params/eb_offset.npy          int32  (C,)
 *     entropy_params/eb_medians.npy         float32 (C,)
 *
 *   GaussianConditional (optional — only for ResidualScaleHyperprior models):
 *     entropy_params/gc_scale_table.npy     float32 (n_scales,)
 *     entropy_params/gc_quantized_cdf.npy   int32  (n_scales, cdf_len_max)
 *     entropy_params/gc_cdf_length.npy      int32  (n_scales,)
 *     entropy_params/gc_offset.npy          int32  (n_scales,)
 *
 * Data layout: C++ inference uses NHWC (the DPU output layout).
 * Batch size N is always 1 in on-board inference; the API accepts it for symmetry.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "rans/rans_interface_cxx.hpp"

namespace ddc {

// Portable banker's rounding (round-half-to-even), independent of FPU mode.
// This matches numpy.round() and torch.round() exactly, including for values
// that land on exactly 0.5.  std::rint also uses round-to-nearest-even but
// reads the FPU rounding mode register, which VART/XIR may have changed.
inline int32_t round_half_to_even(float v)
{
    float flr = std::floor(v);
    float diff = v - flr;
    if (diff < 0.5f)
        return static_cast<int32_t>(flr);
    if (diff > 0.5f)
        return static_cast<int32_t>(flr) + 1;
    // Exactly 0.5 — round to nearest even
    int32_t i = static_cast<int32_t>(flr);
    return (i % 2 == 0) ? i : i + 1;
}

// ---------------------------------------------------------------------------
// EntropyBottleneck
// ---------------------------------------------------------------------------
class EntropyBottleneck {
public:
    EntropyBottleneck() = default;

    // Load parameter tables from a directory containing individual .npy files.
    // Throws std::runtime_error on failure.
    void load_params(const std::filesystem::path& params_dir);

    // Quantize latents: center each channel on its median, then round to the
    // nearest integer (step size 1). `symbols` holds the integer values to be
    // entropy-coded; `indexes` holds each symbol's channel, used to select that
    // channel's probability table. Layout is HWC
    void quantize(const float* z, int H, int W, int32_t* symbols, int32_t* indexes) const;

    // Compress one batch item of latent z.
    // z: flat float32 buffer (H*W*C), layout HWC.
    // H, W: spatial dimensions.
    // use_entropy_opt: true (default) = flattened-CDF + reciprocal rANS coder (4ddbcc8);
    //   false = pre-optimization CDF-lookup + divide baseline. Picked once per call, never
    //   inside the per-symbol loop — driven by BenchPipeline::set_entropy_opt() /
    //   stream_pipeline's --entropy flag.
    // Returns one bitstring per batch item.
    std::vector<uint8_t> compress(const float* z, int H, int W,
                                  bool use_entropy_opt = true) const;

    // Decompress one bitstring back to latent z (H, W, C).
    // Output: flat float32 vector, length H*W*C, layout HWC.
    std::vector<float> decompress(const std::vector<uint8_t>& bitstring,
                                  int H, int W) const;

    int channels() const { return channels_; }
    bool is_loaded() const { return loaded_; }

    // Read-only access to the loaded tables (used by hls/tools/gen_eb_tables.cpp).
    // enc_syms()[enc_row_offsets()[c] + v] is symbol v of channel c,
    // v = 0 .. cdf_lengths()[c] - 2.
    [[nodiscard]] const std::vector<int32_t>& cdf_lengths() const { return cdf_lengths_; }
    [[nodiscard]] const std::vector<int32_t>& offsets() const { return offsets_; }
    [[nodiscard]] const std::vector<float>& medians() const { return medians_; }
    [[nodiscard]] const std::vector<Rans64EncSymbol>& enc_syms() const { return enc_syms_; }
    [[nodiscard]] const std::vector<int32_t>& enc_row_offsets() const { return enc_row_offsets_; }

private:
    int channels_ = 0;
    bool loaded_  = false;

    std::vector<std::vector<int32_t>> quantized_cdf_; // [C][cdf_len]
    std::vector<int32_t>              cdf_lengths_;   // [C]
    std::vector<int32_t>              offsets_;       // [C]
    std::vector<float>                medians_;       // [C]

    // Precomputed reciprocal encoder symbols (built once from quantized_cdf_).
    std::vector<Rans64EncSymbol>      enc_syms_;
    std::vector<int32_t>              enc_row_offsets_;
};

// ---------------------------------------------------------------------------
// GaussianConditional
// ---------------------------------------------------------------------------
class GaussianConditional {
public:
    GaussianConditional() = default;

    void load_params(const std::filesystem::path& params_dir);

    // Compress y (H*W*C float, HWC) given scale estimates (H*W*C float, HWC).
    // means may be nullptr (no mean shift). use_entropy_opt: see EntropyBottleneck::compress.
    std::vector<uint8_t> compress(const float* y, const float* scales,
                                  const float* means,   // may be nullptr
                                  int H, int W, int C,
                                  bool use_entropy_opt = true) const;

    // Decompress one bitstring.
    // scales, means: (H*W*C) — same as compress.
    std::vector<float> decompress(const std::vector<uint8_t>& bitstring,
                                  const float* scales,
                                  const float* means,   // may be nullptr
                                  int H, int W, int C) const;

    bool is_loaded() const { return loaded_; }

private:
    // Map a scale value to its nearest index in scale_table_.
    int32_t scale_index(float scale) const;

    bool loaded_ = false;

    std::vector<float>                scale_table_;    // [n_scales]
    std::vector<std::vector<int32_t>> quantized_cdf_;  // [n_scales][cdf_len]
    std::vector<int32_t>              cdf_lengths_;    // [n_scales]
    std::vector<int32_t>              offsets_;        // [n_scales]

    // Precomputed reciprocal encoder symbols (built once from quantized_cdf_).
    std::vector<Rans64EncSymbol>      enc_syms_;
    std::vector<int32_t>              enc_row_offsets_;
};

} // namespace ddc
