// Table types shared by tools/gen_eb_tables.cpp and the generated headers. Field meanings are
// documented in the generator.
#pragma once

#include <ap_int.h>
#include <cstdint>

/// 1. entry for rANS enc_table
struct EncEntry {
    uint64_t rcp_freq;
    ap_uint<4> rcp_shift;
    ap_uint<17> bias;
    uint16_t freq;
    uint16_t cmpl_freq;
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
