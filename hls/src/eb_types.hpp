// Table types shared by tools/gen_eb_tables.cpp and the generated headers. Field meanings are
// documented in the generator.
#pragma once

#include <ap_int.h>
#include <cstdint>

/// 1. entry for rANS enc_table
struct EncEntry {
    ap_uint<80> rcp_freq; // reciprocal of freq, pre-shifted so the quotient is a fixed bit slice
    uint16_t start;
    uint16_t freq;
};

/// All precomputed entropy-coding tables for one model.
struct EbTables {
    static constexpr int kChannels = 256;
    static constexpr int kValues = 27;
    static constexpr int kLutSize = 256;

    EncEntry enc_table[kChannels][kValues];
    ap_int<8> offset[kChannels];
    ap_uint<5> max_value[kChannels];
    int16_t lut[kChannels][kLutSize];
};
