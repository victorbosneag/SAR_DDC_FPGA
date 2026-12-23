#pragma once

#include <cstdint>

#include "../tools/float_word.hpp"

constexpr int MAX_N = 65536;
// Worst-case output per value: one table symbol (<= 16 bits) + count + 2 nibbles (3 x 4 bits;
// VALUE_BITS = 6 caps raw at 2 nibbles). + 4 words: the 2-word final state plus rounding.
constexpr int MAX_BITS_PER_VALUE = 16 + 3 * 4;
constexpr int MAX_WORDS = MAX_N * MAX_BITS_PER_VALUE / 32 + 4;
// 128-bit words needed for MAX_WORDS 32-bit words
constexpr int MAX_OUT_BEATS = (MAX_WORDS + 3) / 4;

// out holds the bitstream's n_words 32-bit words in reverse order; the caller reverses them.
// They are packed 4 per 128-bit word, lowest first (the layout of a uint32_t array); the last
// 128-bit word is zero-padded.
// q holds H * W * 256 int8 values packed 16 per 128-bit word (lowest first).
void hls_entropy_encode(const word* q, int H, int W, word* out, int& n_words);
