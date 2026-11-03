//
// Created by victorbosneag on 10/13/26.
//

#include "constants.hpp"
#include "hls_math.h"
#include "hls_stream.h"
#include "hls_burst_maxi.h"

#define FLOAT float

typedef ap_uint<128> word;


union fu {
    uint32_t u;
    float f;
};

static void unpack_f32_128bit(word x, FLOAT w[4]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=w complete
    for (int i=0; i<4; i++) {
#pragma HLS UNROLL
        fu t{};
        t.u = static_cast<uint32_t>(x.range(32 * i + 31, 32 * i));
        w[i] = t.f;
    }
}

word pack_f32_128bit(const FLOAT w[4]) {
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

void load(const word* in, hls::stream<word>& stream, int n) {
    for (int i=0; i<n; i++) {
#pragma HLS PIPELINE II=1
        stream.write(in[i]);
    }
}

void compute(hls::stream<word>& in, hls::stream<word>& out, int n) {
    constexpr float denom = 2.0f * (static_cast<float>(ddc::AMP_MAX) - static_cast<float>(ddc::AMP_MIN));
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
        auto in_val = in.read();
        FLOAT amp[4], res[4];
#pragma HLS ARRAY_PARTITION variable=amp complete
#pragma HLS ARRAY_PARTITION variable=res complete
        unpack_f32_128bit(in_val, amp);
        for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
            float logI = hls::log(amp[k] * amp[k] + static_cast<float>(ddc::EPS));
            res[k] = (logI - 2.0f * static_cast<float>(ddc::AMP_MIN)) / denom;
        }
        out.write(pack_f32_128bit(res));
    }
}

void write(word* out, hls::stream<word>& stream, int n) {
    for (int i=0; i<n; i++) {
#pragma HLS PIPELINE II=1
        out[i] = stream.read();
    }
}

void hls_log_norm(const word* in_patch, ap_uint<128>* out_patch, const int N) {


#pragma HLS INTERFACE m_axi port=in_patch offset=slave bundle=gmem0 depth=32768 max_read_burst_length=64
#pragma HLS INTERFACE s_axilite port=in_patch
#pragma HLS INTERFACE m_axi port=out_patch offset=slave bundle=gmem0 depth=32768 max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=out_patch
#pragma HLS INTERFACE s_axilite port=N
#pragma HLS INTERFACE s_axilite port=return

    hls::stream<word> stream_in("input stream");
    hls::stream<word> stream_out("output stream");

#pragma HLS STREAM variable=stream_in depth=2 // cosim obtained value
#pragma HLS STREAM variable=stream_out depth=2 // cosim obtained value

#pragma HLS DATAFLOW
    load(in_patch, stream_in, N / 4);
    compute(stream_in, stream_out, N / 4);
    write(out_patch, stream_out, N / 4);
}