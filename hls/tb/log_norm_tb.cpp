//
// Created by victorbosneag on 10/13/26.
//


#include <ap_int.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <vector>

#include "constants.hpp"
#include "patch_transforms.hpp"
#include "tile_source.hpp"
#include "stream/patching.hpp"
#include "tools/PatchDiff.hpp"
#define LIMIT 1
static constexpr size_t AXI_DEPTH = 32768;


// Resolved from this source file's location, so the testbench runs from any working directory.
static std::string data_dir() {
    const std::string this_file = __FILE__;
    const std::string this_dir = this_file.substr(0, this_file.rfind('/'));
    return this_dir + "/../../data";
}

static std::string data_file(const std::string& name) {
    return data_dir() + "/" + name;
}

struct Diff {
    std::vector<float> float_diff;
    std::vector<uint32_t> bit_diff;
};

void hls_log_norm(const ap_uint<128>* in_patch, ap_uint<128>* out_patch, const int N);

static std::vector<ap_uint<128>> pack_words(const std::vector<float>& v) {
    std::vector<ap_uint<128>> words(v.size() / 4);
    for (size_t i = 0; i < words.size(); ++i) {
        for (int k = 0; k < 4; ++k) {
            uint32_t u;
            std::memcpy(&u, &v[4 * i + k], sizeof(u));
            words[i].range(32 * k + 31, 32 * k) = u;
        }
    }
    return words;
}

static void unpack_words(const std::vector<ap_uint<128>>& words, std::vector<float>& v) {
    for (size_t i = 0; i < v.size() / 4; ++i) {
        for (int k = 0; k < 4; ++k) {
            const uint32_t u = static_cast<uint32_t>(words[i].range(32 * k + 31, 32 * k));
            std::memcpy(&v[4 * i + k], &u, sizeof(u));
        }
    }
}

Diff diff_patches(const std::vector<float>& in, const int H, const int W);
void print_stats(const std::vector<float>& v);
int print_bit_diffs(const std::vector<uint32_t>& v);

int main() {
    std::cout << "Start!" << std::endl;
    const int P = ddc::IMAGE_SIZE;
    auto loaded_tile = ddc::load_tile_whole(data_file("stream_tile_1k_i16.npy"));
    std::cout << "Loaded tile!" << std::endl;
    auto row_offsets = ddc::make_offsets(loaded_tile.H, P, P - 2);
    auto col_offsets = ddc::make_offsets(loaded_tile.W, P, P - 2);

    std::vector<float> patch(P * P * 2);

    int patch_nr = 0;

    for (auto row : row_offsets) {
        for (auto col : col_offsets) {
            if (patch_nr >= LIMIT){break;}
            std::cout << "Processing patch: R: " << row << " C: " << col << std::endl;
            ddc::fill_patch(patch.data(), loaded_tile.data.data(), row, col, P, loaded_tile.W);

            int N = P * P * 2;
            std::vector<float> out_hls(N);
            std::vector<float> out_cpu(N);
            auto in_words = pack_words(patch);
            in_words.resize(AXI_DEPTH);
            std::vector<ap_uint<128>> out_words(AXI_DEPTH);
            hls_log_norm(in_words.data(), out_words.data(), N);
            unpack_words(out_words, out_hls);
            ddc::normalize_patch(patch.data(), out_cpu.data(), P, P);
            ddc::PatchDiff patch_diff(out_hls, out_cpu);
            ddc::Diff diff = patch_diff.get_diffs();

            patch_diff.print_diff_stats();
            int cnt_bit_diffs = patch_diff.print_bit_diffs();
            const std::string float_diff_path = data_file(
                "hls_log_norm_diffs/float_diff_r" + std::to_string(row) + "_c" + std::to_string(col) + ".npy");
            const std::string xor_diff_path = data_file(
                "hls_log_norm_diffs/xor_diff_r" + std::to_string(row) + "_c" + std::to_string(col) + ".npy");
            ddc::npy_save_float32(float_diff_path, diff.float_diff.data(),
                {static_cast<size_t>(P), static_cast<size_t>(P), 2});
            ddc::npy_save_uint32(xor_diff_path, diff.bit_diff.data(),
                {static_cast<size_t>(P), static_cast<size_t>(P), 2});
            if (cnt_bit_diffs) {
                return 1;
            }
            patch_nr++;
        }
    }
    return 0;
}
