//
// Created by victorbosneag on 10/13/26.
//


#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <vector>

#include "constants.hpp"
#include "patch_transforms.hpp"
#include "tile_source.hpp"
#include "stream/patching.hpp"
#define LIMIT 3

template <typename To, typename From>
To bit_cast_compat(const From& src) noexcept {
    static_assert(sizeof(To) == sizeof(From), "size mismatch");
    static_assert(std::is_trivially_copyable<To>::value, "To not trivially copyable");
    static_assert(std::is_trivially_copyable<From>::value, "From not trivially copyable");
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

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

void hls_log_norm(const float* in_patch, float* out_patch, const int N);
Diff diff_patches(const std::vector<float>& in, const int H, const int W);
void print_stats(const std::vector<float>& v);
int print_bit_diffs(const std::vector<uint32_t>& v);

int main() {
    std::cout << "Start!" << std::endl;
    // const int H = ddc::IMAGE_SIZE;
    // const int W = ddc::IMAGE_SIZE;
    // const int N = H * W * 2;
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
            Diff diff = diff_patches(patch, P, P);
            print_stats(diff.float_diff);
            int cnt_bit_diffs = print_bit_diffs(diff.bit_diff);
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

Diff diff_patches(const std::vector<float>& in, const int H, const int W) {
    const size_t N = in.size();
    assert(N == H * W * 2);
    std::vector<float> out_hls(N);
    std::vector<float> out_cpu(N);
    std::vector<float> diff(N);
    std::vector<uint32_t> xor_diff(N);
    hls_log_norm(in.data(), out_hls.data(), N);
    ddc::normalize_patch(in.data(), out_cpu.data(), H, W);
    for (int i=0; i<N; i++) {
        diff[i] = out_hls[i] - out_cpu[i];
        xor_diff[i] = bit_cast_compat<uint32_t>(out_hls[i]) ^ bit_cast_compat<uint32_t>(out_cpu[i]);
    }
    return Diff{
        diff,
        xor_diff
    };
}

void print_stats(const std::vector<float>& v) {
    double mn = v[0], mx = v[0], sum = 0.0;
    for (float x : v) {
        mn = std::min(mn, (double)x);
        mx = std::max(mx, (double)x);
        sum += x;
    }
    const double mean = sum / v.size();
    double sq = 0.0;
    for (float x : v) {
        sq += (x - mean) * (x - mean);
    }
    const double std_dev = std::sqrt(sq / v.size());
    std::printf("min=%g max=%g avg=%g std=%g\n", mn, mx, mean, std_dev);
}

int print_bit_diffs(const std::vector<uint32_t>& v) {
    size_t cnt = 0;
    for (auto x : v) {
        if (x != 0) {
            cnt++;
        }
    }
    std::printf("bit diffs=%ld\n", cnt);
    return cnt;
}