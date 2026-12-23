#pragma once
// stream_pipeline.hpp — sequential streaming compressor (stream_seq).
//
// Reads a [H,W,2] tile, walks the 256x256 patch grid (row-major: azimuth-outer, range-inner;
// stride = 256 - overlap, last patch snapped flush to the edge so the full tile is covered), runs
// the existing BenchPipeline compress stages per patch, and writes a .ddc (ddc_io.hpp). This is the
// baseline before the P0/P2 pipelined executors. See docs/onboard_pipeline.md.

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "bench_pipeline.hpp"

namespace ddc {

// Accumulator over an optional: unset (nullopt) = stage never ran on this path/architecture;
// the first += engages it, so a set value of 0 means "ran, took no time" and stays distinct.
template <typename T>
struct AccOptional : std::optional<T> {

    using std::optional<T>::optional;

    AccOptional& operator+=(const T& d) {
        this->emplace(this->value_or(T{}) + d);
        return *this;
    }
};

struct StreamOptions {
    std::filesystem::path xmodel;    // active_model/*.xmodel
    std::filesystem::path params;    // entropy_params/ directory
    std::filesystem::path manifest;  // manifest.json (model_name -> arch)
    std::filesystem::path tile;      // input tile [H,W,2] float32 (.npy)
    std::filesystem::path out_ddc;   // output: .ddc (compress) or recon .npy (decode)
    std::filesystem::path decode_ddc;  // if set: decode this .ddc instead of compressing a tile
    std::string tile_id;             // empty -> derived from tile filename stem
    int max_rows = -1;               // -1 = all azimuth patch-rows (else cap, for quick tests)
    int overlap = 2;                 // patch overlap px; stride = 256 - overlap. 2 = streaming default (U5 seam study); 0 = snap-covered non-overlap
    bool windowed = false;           // stream row-blocks (one patch-row in DDR) vs load whole tile
    bool s1 = false;                 // channel-parallel g_a(real)‖g_a(imag) on two DPU cores
    bool p0 = false;                 // pipeline overlap: K workers, DPU serialized, CPU overlapped
    bool fanout = false;             // --p0 modifier: K independent DPU lanes (own pipeline, no mutex)
    bool lane_major = false;         // --fanout: naive pipeline-major runner creation (baseline; else pinned)
    int threads = 3;                 // worker count for --p0 (= DPU lanes when --fanout)
    bool prefetch = false;           // double-buffer: read row-block N+1 while compressing N (windowed)
    NormalizationMethod normalization_method = NormalizationMethod::Linear; // normalize / denorm method (default Linear)
    bool entropy = false;            // rANS flattened-CDF + reciprocal coder (4ddbcc8); off = pre-opt CDF-lookup + divide baseline
    EntropyMethod entropy_method = EntropyMethod::CPU; // FP/ResFP y-stream encoder: CPU rANS, or the EntropyEncode HLS kernel (--hw-entropy)
    bool power = false;              // sample INA226/PMBus board power across the compress phase
    std::filesystem::path trace_out; // if set (--trace, --fanout only): dump per-lane stage timeline CSV
    bool verbose = false;
    bool json = false;               // if set a json is outputed with all data from StreamResult
    std::string json_report_file; // file report is outputted to if json is set.
};

// Per-lane timing for --fanout diagnosis (empty unless fanout). Each lane = one worker owning its
// own BenchPipeline on its own DPU core. Placement proxy: compare each lane's g_a ms/call to the
// 1-lane solo — ~1.0x = clean (own core), >~1.25x = that lane's g_a is queued behind another on a
// shared core. A *uniform* inflation across lanes is NOT a DDR/weight-load roof: three g_a colliding
// on one core (--lane-major) gives the same flat signature; the absolute ratio to solo separates them
// (g_a is compute-bound, so a clean <=3-lane split shows ~no inflation). Totals (ms); the reporter
// divides by patches / (2·patches for g_a's two calls) for per-call means.
struct LanePerf {
    int lane = 0;
    long patches = 0;                 // patches this lane processed (dynamic, load-balanced)
    double ga_ms = 0;                 // total in stage_ga (2 g_a DPU calls/patch + interleave)
    double ha_ms = 0, hs_ms = 0;      // SHyp hyperprior DPU stages
    double normalize_ms = 0, entropy_ms = 0;  // CPU stages (contention context)
};

struct StreamResult {
    int grid_r = 0, grid_a = 0, n_patches = 0;   // range x azimuth patch counts
    uint64_t payload_bytes = 0, file_bytes = 0;
    double bpp = 0.0;
    // per-bucket wall-clock totals (ms)
    double t_read_ms = 0, t_patchify_ms = 0, t_normalize_ms = 0, t_dpu_ms = 0,
           t_entropy_ms = 0, t_write_ms = 0, t_total_ms = 0;
    // t_dpu_ms / t_entropy_ms split per BenchPipeline::stage_* call — sequential path only
    // (stream_compress_tile); the two aggregates stay the sums, so downstream readers are unaffected.
    // Names match benchmark_hardware's StageTimer labels (bench_configs.cpp) so a seq breakdown and
    // an s0 one compare key-for-key. The p0/fan-out paths leave these at 0: their per-lane totals
    // live in lane_perf. Stages the architecture does not run (h_*, eb_decompress, gc_compress for FP/ResFP)
    // stay unset, so they are distinguishable from a measured 0.
    AccOptional<double> t_ga_ms, t_ha_ms, t_hs_ms;
    AccOptional<double> t_eb_compress_ms, t_eb_decompress_ms, t_gc_compress_ms;
    // power (only when --power and INA226 sensors present)
    bool power_ok = false;
    double avg_power_w = 0.0;                     // MPSoC group (PS+PL) mean over the compress phase
    double energy_j = 0.0;                        // avg_power_w * window duration
    std::map<std::string, double> power_groups;   // mean W per rail-group (DPU_fabric, PS, PL, …)
    std::vector<LanePerf> lane_perf;              // per-lane timing (only populated by --fanout)

    // Write this result as indented JSON to `path` (--json report). Sections: grid/size counts,
    // timing_ms (buckets), stages_ms (per-stage split), power, lanes (--fanout), and datetime.
    // Stages that never ran and an unmeasured power sample are null, not 0.
    // Throws std::runtime_error if the file cannot be written.
    void to_json(const std::filesystem::path& path) const;
};

// Compress a whole tile into a .ddc. Throws std::runtime_error on any missing/invalid input.
StreamResult stream_compress_tile(const StreamOptions& opt);

// Approach-A pipeline overlap (stream_p0): K worker threads process patches concurrently. Records are
// placed by patch index, so the .ddc is byte-identical to stream_compress_tile regardless of schedule.
//   default (--p0)        : ONE shared BenchPipeline; the DPU is serialized by a mutex while the A53s
//                           overlap normalize/entropy. Composes with --s1 (g_a channel-parallel).
//   --fanout (--p0 only)  : K INDEPENDENT BenchPipelines, one per worker, DPU mutex dropped — each
//                           lane runs its own g_a on its own DPU core (VART round-robin), so the DPU
//                           runs on up to 3 cores concurrently. N1 data-parallel fan-out; excludes
//                           --s1 (both would contend for the same 3 cores). Fills res.lane_perf.
StreamResult stream_compress_tile_p0(const StreamOptions& opt);

// Decode a .ddc back to per-patch linear-amplitude reconstructions, written as [n,256,256] float32
// (record order). Reuses the existing decompress stages (SHyp: EB->h_s->GC->g_s; FP: EB->g_s).
StreamResult stream_decode_ddc(const StreamOptions& opt);

}  // namespace ddc
