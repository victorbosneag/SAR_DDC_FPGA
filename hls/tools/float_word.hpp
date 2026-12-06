#pragma once

#include <ap_int.h>
#include <cstdint>

typedef ap_uint<128> word;

union fu {
    uint32_t u;
    float f;
};

inline void unpack_f32_128bit(word x, float w[4]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    for (int i = 0; i < 4; i++) {
#pragma HLS UNROLL
        fu t{};
        t.u = static_cast<uint32_t>(x.range(32 * i + 31, 32 * i));
        w[i] = t.f;
    }
}

inline word pack_f32_128bit(const float w[4]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    ap_uint<128> x = 0;
    for (int i = 0; i < 4; i++) {
#pragma HLS UNROLL
        fu t{};
        t.f = w[i];
        x.range(32 * i + 31, 32 * i) = t.u;
    }
    return x;
}

inline void unpack_i8_128bit(word x, int8_t w[16]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    for (int i = 0; i < 16; i++) {
#pragma HLS UNROLL
        w[i] = static_cast<int8_t>(static_cast<uint8_t>(x.range(8 * i + 7, 8 * i)));
    }
}

inline word pack_i8_128bit(const int8_t w[16]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    ap_uint<128> x = 0;
    for (int i = 0; i < 16; i++) {
#pragma HLS UNROLL
        x.range(8 * i + 7, 8 * i) = static_cast<uint8_t>(w[i]);
    }
    return x;
}
