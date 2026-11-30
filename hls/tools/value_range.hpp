#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

#include "../src/eb_types.hpp"

constexpr int signedBitsForValue(std::int64_t v) {
    auto u = static_cast<std::uint64_t>(v < 0 ? ~v : v);
    int n = 1;  // sign bit
    while (u != 0) {
        u >>= 1;
        ++n;
    }
    return n;
}

constexpr int signedBitsRequired(std::int64_t min, std::int64_t max) {
    return std::max(signedBitsForValue(min), signedBitsForValue(max));
}

/// Takes the arrays of an EbTables (t.lut, t.offset) or of a generated header (kLut, kOffset).
inline std::string get_value_range(const std::int16_t (&lut)[EbTables::kChannels][EbTables::kLutSize],
                                   const ap_int<8> (&offset)[EbTables::kChannels]) {
    int lo = INT_MAX;
    int hi = INT_MIN;
    for (int c = 0; c < EbTables::kChannels; ++c) {
        for (int i = 0; i < EbTables::kLutSize; ++i) {
            const int value = lut[c][i] - offset[c].to_int();
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
    }
    return "value range " + std::to_string(lo) + " to " + std::to_string(hi) +
           ". Required bits: " + std::to_string(signedBitsRequired(lo, hi));
}
