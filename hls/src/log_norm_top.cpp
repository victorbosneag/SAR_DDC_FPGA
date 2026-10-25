//
// Created by victorbosneag on 10/13/26.
//

#include "constants.hpp"
#include "hls_math.h"

#define FLOAT float

void hls_log_norm(const FLOAT* in_patch, FLOAT* out_patch, const int N) {


#pragma HLS INTERFACE m_axi port=in_patch offset=slave bundle=gmem0 depth=131072
#pragma HLS INTERFACE s_axilite port=in_patch
#pragma HLS INTERFACE m_axi port=out_patch offset=slave bundle=gmem0 depth=131072
#pragma HLS INTERFACE s_axilite port=out_patch
#pragma HLS INTERFACE s_axilite port=N
#pragma HLS INTERFACE s_axilite port=return
// #pragma HLS DATAFLOW

    const float denom = 2.0f * (static_cast<float>(ddc::AMP_MAX) - static_cast<float>(ddc::AMP_MIN));
    for (int i = 0; i < N; ++i) {
        float amp  = in_patch[i];
        float logI = hls::log(amp * amp + static_cast<float>(ddc::EPS));
        out_patch[i] = (logI - 2.0f * static_cast<float>(ddc::AMP_MIN)) / denom;

    }
}