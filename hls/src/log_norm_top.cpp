//
// Created by victorbosneag on 10/13/26.
//

#include "constants.hpp"
#include "hls_math.h"

#define FLOAT float


union fu {
    uint32_t u;
    float f;
};

static void unpack_f32_128bit(ap_uint<128> x, FLOAT w[4]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    for (int i=0; i<4; i++) {
#pragma HLS UNROLL
        fu t{};
        t.u = static_cast<uint32_t>(x.range(32 * i + 31, 32 * i));
        w[i] = t.f;
    }
}

static ap_uint<128> pack_f32_128bit(FLOAT w[4]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    ap_uint<128> x = 0;
    for (int i=0; i<4; i++) {
#pragma HLS UNROLL
        fu t{};
        t.f = w[i];
        x.range(32 * i + 31, 32 * i) = t.u;
    }
    return x;
}


void hls_log_norm(const ap_uint<128>* in_patch, ap_uint<128>* out_patch, const int N) {


#pragma HLS INTERFACE m_axi port=in_patch offset=slave bundle=gmem0 depth=32768
#pragma HLS INTERFACE s_axilite port=in_patch
#pragma HLS INTERFACE m_axi port=out_patch offset=slave bundle=gmem0 depth=32768
#pragma HLS INTERFACE s_axilite port=out_patch
#pragma HLS INTERFACE s_axilite port=N
#pragma HLS INTERFACE s_axilite port=return

    const float denom = 2.0f * (static_cast<float>(ddc::AMP_MAX) - static_cast<float>(ddc::AMP_MIN));
    const int n_words = N / 4;
    for (int i = 0; i < n_words; ++i) {
#pragma HLS PIPELINE II=1
        FLOAT amp[4], res[4];
#pragma HLS ARRAY_PARTITION variable=amp complete
#pragma HLS ARRAY_PARTITION variable=res complete
        unpack_f32_128bit(in_patch[i], amp);
        for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
            float logI = hls::log(amp[k] * amp[k] + static_cast<float>(ddc::EPS));
            res[k] = (logI - 2.0f * static_cast<float>(ddc::AMP_MIN)) / denom;
        }
        out_patch[i] = pack_f32_128bit(res);
    }
}