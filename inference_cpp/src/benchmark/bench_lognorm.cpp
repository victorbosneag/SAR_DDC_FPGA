//
// Created by victorbosneag on 10/26/26.
//
// Benchmark: log-normalisation on the HLS kernel (hls_kernel::LogNormCore) vs the CPU transforms
// in patch_transforms.hpp (scalar + NEON), on patches cut from the SLC test tile (same data and
// patch grid as hls/tb/log_norm_tb.cpp).
//
// Uses the first N_PATCHES patches (row-major, snap grid) and reports mean ms/patch per path
// after WARMUP_PASSES untimed passes, plus per-patch HW-vs-CPU diff stats (min/max/mean/std,
// differing raw words) via ddc::PatchDiff.
//
// Usage: bench_lognorm [--output result.json]   (default: bench_lognorm.json)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <cstring>

#include "DMABuffer.hpp"
#include "LogNormCore.hpp"
#include "PatchDiff.hpp"
#include "constants.hpp"
#include "patch_transforms.hpp"
#include "stream/patching.hpp"
#include "tile_source.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* UIO_NAME = "lognorm";
constexpr const char* IN_BUF_NAME = "log_norm_in";
constexpr const char* OUT_BUF_NAME = "log_norm_out";

constexpr int N_PATCHES = 8;  // patches taken from the tile, row-major over the snap grid
constexpr int WARMUP_PASSES = 3;


std::string data_file(const std::string& name)
{
    const std::string this_file = __FILE__;
    return this_file.substr(0, this_file.rfind('/')) + "/../../../data/" + name;
}

// Mean ms per patch of fn(patch_index) over all patches, after WARMUP_PASSES untimed passes.
template <typename F>
double mean_ms_per_patch(F&& fn, int n_patches)
{
    for (int w = 0; w < WARMUP_PASSES; ++w)
        for (int i = 0; i < n_patches; ++i) fn(i);
    const auto t0 = Clock::now();
    for (int i = 0; i < n_patches; ++i) fn(i);
    const auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / n_patches;
}

// JSON record of one patch's diff (float diff = cpu - hw, as in PatchDiff) + count of differing words.
nlohmann::json diff_json(ddc::PatchDiff& d)
{
    const auto diffs = d.get_diffs();
    const std::vector<float>& v = diffs.float_diff;
    double mn = v[0], mx = v[0], sum = 0.0;
    for (const float x : v) {
        mn = std::min(mn, static_cast<double>(x));
        mx = std::max(mx, static_cast<double>(x));
        sum += x;
    }
    const double mean = sum / v.size();
    double sq = 0.0;
    for (const float x : v) sq += (x - mean) * (x - mean);
    size_t bit_diffs = 0;
    for (const uint32_t x : diffs.bit_diff) bit_diffs += (x != 0);
    nlohmann::json j;
    j["min"] = mn;
    j["max"] = mx;
    j["mean"] = mean;
    j["std"] = std::sqrt(sq / v.size());
    j["bit_diffs"] = bit_diffs;
    return j;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        std::string output = "bench_lognorm.json";
        for (int a = 1; a < argc; ++a) {
            const std::string arg = argv[a];
            if (arg == "--output" && a + 1 < argc) output = argv[++a];
            else throw std::runtime_error("usage: bench_lognorm [--output result.json]");
        }

        const int P = ddc::IMAGE_SIZE;
        const size_t n = static_cast<size_t>(P) * P * 2;

        const auto tile = ddc::load_tile_whole(data_file("stream_tile_1k_i16.npy"));
        const auto rows = ddc::make_offsets(tile.H, P, P - 2);
        const auto cols = ddc::make_offsets(tile.W, P, P - 2);

        std::vector<std::vector<float>> in;
        for (int r : rows)
            for (int c : cols) {
                if (static_cast<int>(in.size()) >= N_PATCHES) break;
                in.emplace_back(n);
                ddc::fill_patch(in.back().data(), tile.data.data(), r, c, P, tile.W);
            }
        const int np = static_cast<int>(in.size());
        std::vector<std::vector<float>> out_cpu(np, std::vector<float>(n)),
            out_neon(np, std::vector<float>(n)), out_hw(np, std::vector<float>(n));

        hls_kernel::LogNormCore core(UIO_NAME);
        hls_kernel::DMABuffer in_dma(IN_BUF_NAME, hls_kernel::SyncDirection::ToDevice);
        hls_kernel::DMABuffer out_dma(OUT_BUF_NAME, hls_kernel::SyncDirection::FromDevice);
        const size_t bytes = n * sizeof(float);
        if (in_dma.size() < bytes * np || out_dma.size() < bytes * np)
            throw std::runtime_error("DMA buffers smaller than " + std::to_string(np) + " patches");

        for (int i = 0; i < np; ++i)
            std::memcpy(static_cast<char*>(in_dma.data()) + i * bytes, in[i].data(), bytes);

        const double t_cpu = mean_ms_per_patch(
            [&](int i) { ddc::normalize_patch(in[i].data(), out_cpu[i].data(), P, P); }, np);
        const double t_neon = mean_ms_per_patch(
            [&](int i) { ddc::normalize_patch_neon(in[i].data(), out_neon[i].data(), P, P); }, np);
        const double t_hw = mean_ms_per_patch(
            [&](int i) { core(in_dma, out_dma, i * static_cast<int>(bytes), i * static_cast<int>(bytes), P, P); },
            np);

        for (int i = 0; i < np; ++i)
            std::memcpy(out_hw[i].data(), static_cast<char*>(out_dma.data()) + i * bytes, bytes);

        std::printf("%d patches of %dx%d (HW2)\n", np, P, P);
        std::printf("  cpu scalar : %8.3f ms/patch\n", t_cpu);
        std::printf("  cpu neon   : %8.3f ms/patch\n", t_neon);
        std::printf("  hls kernel : %8.3f ms/patch\n", t_hw);

        nlohmann::json out;
        out["n_patches"] = np;
        out["patch_size"] = P;
        out["warmup_passes"] = WARMUP_PASSES;
        out["ms_per_patch"] = {{"cpu_scalar", t_cpu}, {"cpu_neon", t_neon}, {"hls_kernel", t_hw}};
        out["patches"] = nlohmann::json::array();

        for (int i = 0; i < np; ++i) {
            std::printf("\npatch %d, HW vs CPU scalar:\n", i);
            ddc::PatchDiff scalar_diff = ddc::PatchDiff(out_hw[i], out_cpu[i]);
            scalar_diff.print_diff_stats();
            // ReSharper disable once CppExpressionWithoutSideEffects
            scalar_diff.print_bit_diffs();
            std::printf("patch %d, HW vs CPU neon:\n", i);
            ddc::PatchDiff neon_diff = ddc::PatchDiff(out_hw[i], out_neon[i]);
            neon_diff.print_diff_stats();
            // ReSharper disable once CppExpressionWithoutSideEffects
            neon_diff.print_bit_diffs();
            out["patches"].push_back({{"index", i},
                                      {"hw_vs_cpu_scalar", diff_json(scalar_diff)},
                                      {"hw_vs_cpu_neon", diff_json(neon_diff)}});
        }

        std::ofstream f(output);
        if (!f) throw std::runtime_error("cannot open output file: " + output);
        f << out.dump(4) << "\n";
        std::printf("\nWrote %s\n", output.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
