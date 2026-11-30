#pragma once

#include <cstdint>

constexpr int MAX_N = 65536;
constexpr int MAX_SYMS_PER_VALUE = 10;
constexpr int MAX_WORDS = MAX_N * MAX_SYMS_PER_VALUE + 2;

void hls_entropy_encode(const int8_t* q, int H, int W, uint32_t* out, int& n_words);
