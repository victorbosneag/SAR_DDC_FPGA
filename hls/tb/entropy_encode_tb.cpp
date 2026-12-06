#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

#include "entropy_encode_top.hpp"
#include "gen/eb_tables.hpp"
#include "rans/rans64.h"

constexpr uint32_t PRECISION = 16;
constexpr uint32_t BYPASS_PRECISION = 4;
constexpr uint32_t MAX_BYPASS_VAL = (1u << BYPASS_PRECISION) - 1u;
constexpr int C = EbTables::kChannels;
static_assert(C % 16 == 0, "q is packed 16 int8 per 128-bit word");

struct DecSym {
    uint32_t start;
    uint32_t freq;
};

static DecSym dec_table[C][EbTables::kValues];

static bool build_dec_tables() {
    for (int c = 0; c < C; ++c) {
        const int max_value = eb_tables::kMaxValue[c].to_int();
        uint32_t expected = 0;
        for (int s = 0; s <= max_value; ++s) {
            const EncEntry &e = eb_tables::kEncTable[c][s];
            const uint32_t freq = e.freq;
            const uint32_t start = e.start;
            if (freq == 0 || start != expected) {
                std::printf("bad table: channel %d symbol %d start=%u freq=%u expected start=%u\n",
                            c, s, start, freq, expected);
                return false;
            }
            dec_table[c][s] = {start, freq};
            expected += freq;
        }
        if (expected != (1u << PRECISION)) {
            std::printf("bad table: channel %d frequencies sum to %u\n", c, expected);
            return false;
        }
    }
    return true;
}

static uint32_t dec_get_bits(Rans64State *r, uint32_t **pptr, uint32_t n_bits) {
    const uint32_t val = static_cast<uint32_t>(*r & ((1u << n_bits) - 1u));
    *r >>= n_bits;
    Rans64DecRenorm(r, pptr);
    return val;
}

static int expected_symbol(int c, int8_t q) {
    return eb_tables::kLut[c][q + EbTables::kLutSize / 2];
}

static bool decode_and_check(const std::string &name, const int8_t *q, int n,
                             uint32_t *words, int n_words) {
    uint32_t *ptr = words;
    uint32_t *const end = words + n_words;
    Rans64State rans;
    Rans64DecInit(&rans, &ptr);

    for (int i = 0; i < n; ++i) {
        const int c = i % C;
        const int max_value = eb_tables::kMaxValue[c].to_int();
        const int offset = eb_tables::kOffset[c].to_int();

        const uint32_t cum = Rans64DecGet(&rans, PRECISION);
        int s = 0;
        while (s < max_value && cum >= dec_table[c][s].start + dec_table[c][s].freq) ++s;
        Rans64DecAdvance(&rans, &ptr, dec_table[c][s].start, dec_table[c][s].freq, PRECISION);

        int value = s;
        if (value == max_value) {
            uint32_t val = dec_get_bits(&rans, &ptr, BYPASS_PRECISION);
            uint32_t n_bypass = val;
            while (val == MAX_BYPASS_VAL) {
                val = dec_get_bits(&rans, &ptr, BYPASS_PRECISION);
                n_bypass += val;
            }
            uint32_t raw_val = 0;
            for (uint32_t j = 0; j < n_bypass && j < 8; ++j)
                raw_val |= dec_get_bits(&rans, &ptr, BYPASS_PRECISION) << (j * BYPASS_PRECISION);
            value = static_cast<int>(raw_val >> 1);
            if (raw_val & 1u) value = -value - 1;
            else value += max_value;
        }

        if (ptr > end) {
            std::printf("FAIL %-28s read past n_words at symbol %d\n", name.c_str(), i);
            return false;
        }

        const int symbol = value + offset;
        const int ref = expected_symbol(c, q[i]);
        if (symbol != ref) {
            std::printf("FAIL %-28s symbol %d (c=%d q=%d) decoded=%d expected=%d\n",
                        name.c_str(), i, c, q[i], symbol, ref);
            return false;
        }
    }

    if (ptr != end) {
        std::printf("FAIL %-28s decoder consumed %ld of %d words\n", name.c_str(),
                    static_cast<long>(ptr - words), n_words);
        return false;
    }
    if (rans != RANS64_L) {
        std::printf("FAIL %-28s final decoder state 0x%016llx, expected 0x%016llx\n",
                    name.c_str(), static_cast<unsigned long long>(rans),
                    static_cast<unsigned long long>(RANS64_L));
        return false;
    }
    return true;
}

static bool run_case(const std::string &name, const int8_t *q, int H, int W) {
    static uint32_t out[MAX_WORDS];
    static word wide_out[MAX_OUT_BEATS];
    int n_words = -1;
    const int n = H * W * C;

    static word wide_q[MAX_N / 16];
    for (int i = 0; i < n / 16; ++i) wide_q[i] = pack_i8_128bit(q + 16 * i);

    for (word &w: wide_out) w = 0;
    hls_entropy_encode(wide_q, H, W, wide_out, n_words);

    if (n_words < 2 || n_words > MAX_WORDS) {
        std::printf("FAIL %-28s n_words=%d out of range\n", name.c_str(), n_words);
        return false;
    }
    for (int i = 0; i < MAX_WORDS; ++i)
        out[i] = static_cast<uint32_t>(wide_out[i / 4].range(32 * (i % 4) + 31, 32 * (i % 4)));
    for (int i = (n_words + 3) / 4 * 4; i < MAX_WORDS; ++i) {
        if (out[i] != 0) {
            std::printf("FAIL %-28s write past n_words at %d\n", name.c_str(), i);
            return false;
        }
    }
    // The kernel writes the words in reverse
    std::reverse(out, out + n_words);
    if (!decode_and_check(name, q, n, out, n_words)) return false;

    std::printf("PASS %-28s %2dx%-2d n=%6d words=%6d\n", name.c_str(), H, W, n, n_words);
    return true;
}

static double coded_bits(int c, int8_t q) {
    const int value = expected_symbol(c, q) - eb_tables::kOffset[c].to_int();
    const int max_value = eb_tables::kMaxValue[c].to_int();
    if (value >= 0 && value < max_value)
        return PRECISION - std::log2(static_cast<double>(dec_table[c][value].freq));

    const uint32_t raw_val = (value < 0)
                                 ? static_cast<uint32_t>(-2 * value - 1)
                                 : static_cast<uint32_t>(2 * (value - max_value));
    int n_bypass = 0;
    while (n_bypass < 8 && (raw_val >> (n_bypass * BYPASS_PRECISION)) != 0) ++n_bypass;
    return PRECISION - std::log2(static_cast<double>(dec_table[c][max_value].freq)) +
           BYPASS_PRECISION * (1 + n_bypass);
}

int main(int argc, char **argv) {
    // --lite: run only the cases with at most LITE_MAX_PIXELS pixels
    bool lite = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--lite") {
            lite = true;
        } else {
            std::printf("unknown argument '%s' (usage: %s [--lite])\n", argv[i], argv[0]);
            return 1;
        }
    }

    if (!build_dec_tables()) return 1;

    static int8_t q[MAX_N];
    int n_fail = 0;
    int n_case = 0;
    int n_skip = 0;
    constexpr int LITE_MAX_PIXELS = 16;
    auto run = [&](const std::string &name, int H, int W) {
        if (lite && H * W > LITE_MAX_PIXELS) {
            ++n_skip;
            return;
        }
        ++n_case;
        if (!run_case(name, q, H, W)) ++n_fail;
    };

    const int P = MAX_N / C;

    // Every channel sees every q (-128 .. 127) once, ascending along the 256 pixels
    for (int p = 0; p < P; ++p)
        for (int c = 0; c < C; ++c) q[p * C + c] = static_cast<int8_t>(p - 128);
    run("all_q_ramp", 16, 16);

    // Same (channel, q) coverage, descending
    for (int p = 0; p < P; ++p)
        for (int c = 0; c < C; ++c) q[p * C + c] = static_cast<int8_t>(127 - p);
    run("all_q_ramp_desc", 16, 16);

    // Same coverage, each channel's ramp starts at a different q, so neighbouring channels differ
    const int strides[] = {1, 37, 101, 255};
    for (int s: strides) {
        for (int p = 0; p < P; ++p)
            for (int c = 0; c < C; ++c)
                q[p * C + c] = static_cast<int8_t>(((p + s * c) & 0xFF) - 128);
        run("all_q_rotated_s" + std::to_string(s), 16, 16);
    }

    // Same coverage, q order along the pixels scrambled (167 is odd, so p * 167 hits every q)
    for (int p = 0; p < P; ++p)
        for (int c = 0; c < C; ++c)
            q[p * C + c] = static_cast<int8_t>(((p * 167 + c) & 0xFF) - 128);
    run("all_q_permuted", 16, 16);

    // Constant patches: near-zero values (short streams) and both int8 extremes (all escapes)
    const int8_t constants[] = {0, -128, 127, -1, 1};
    for (int8_t v: constants) {
        for (int i = 0; i < MAX_N; ++i) q[i] = v;
        run("const_" + std::to_string(v), 16, 16);
    }

    // Longest bitstream: each channel gets its most expensive q, to stress the output buffer bound
    int8_t worst[C];
    for (int c = 0; c < C; ++c) {
        double best = -1.0;
        for (int v = -128; v <= 127; ++v) {
            const double bits = coded_bits(c, static_cast<int8_t>(v));
            if (bits > best) {
                best = bits;
                worst[c] = static_cast<int8_t>(v);
            }
        }
    }
    for (int i = 0; i < MAX_N; ++i) q[i] = worst[i % C];
    run("worst_case_length", 16, 16);

    // Uniform random q: many escapes, in random rANS states
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> uni(-128, 127);
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < MAX_N; ++i) q[i] = static_cast<int8_t>(uni(rng));
        run("random_uniform_" + std::to_string(k), 16, 16);
    }

    // Gaussian q around 0: closer to real latents, mostly in-table symbols with occasional escapes
    std::normal_distribution<double> gauss(0.0, 12.0);
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < MAX_N; ++i) {
            const long r = std::lround(gauss(rng));
            q[i] = static_cast<int8_t>(r < -128 ? -128 : (r > 127 ? 127 : r));
        }
        run("random_gauss_" + std::to_string(k), 16, 16);
    }

    // Smaller and non-square patches: H * W sets every loop bound in the kernel
    const int shapes[][2] ={{1, 1}, {1, 16}, {16, 1}, {3, 5}, {8, 8}, {15, 16}};
    for (const auto &s: shapes) {
        for (int i = 0; i < s[0] * s[1] * C; ++i) q[i] = static_cast<int8_t>(uni(rng));
        run("shape_" + std::to_string(s[0]) + "x" + std::to_string(s[1]), s[0], s[1]);
    }

    std::printf("entropy_encode testbench%s: %d/%d cases passed", lite ? " (lite)" : "",
                n_case - n_fail, n_case);
    if (n_skip > 0) std::printf(", %d skipped", n_skip);
    std::printf("\n");
    return n_fail == 0 ? 0 : 1;
}
