// main_stream.cpp — CLI for the sequential streaming compressor (stream_pipeline binary).
//
// Example:
//   stream_pipeline --xmodel active_model/*.xmodel --params active_model/entropy_params
//                   --tile <tile>.npy --out out.ddc [--manifest manifest.json] [--max-rows N]

#include <cstdio>
#include <stdexcept>
#include <string>

#include "patch_transforms.hpp"  // ddc::neon_math_maxrelerr for --neon-check
#include "stream/stream_pipeline.hpp"

static const char* USAGE =
    "usage: stream_pipeline --xmodel <m.xmodel> --params <entropy_params> --tile <tile.npy> "
    "--out <out.ddc>\n"
    "                       [--manifest <manifest.json>] [--tile-id <name>] [--max-rows N]\n"
    "                       [--overlap N] [--windowed] [--s1] [--p0] [--fanout] [--lane-major] [--threads N] [--prefetch] [--neon] [--hw-norm] [--entropy] [--hw-entropy]\n"
    "                       [--power] [--trace <file.csv>] [--json <report.json>] [--verbose]\n"
    "                       |   --neon-check  (NEON err)";

int main(int argc, char** argv) {
    ddc::StreamOptions o;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return std::string(argv[++i]);
            };
            if (a == "--xmodel") o.xmodel = next();
            else if (a == "--params") o.params = next();
            else if (a == "--manifest") o.manifest = next();
            else if (a == "--tile") o.tile = next();
            else if (a == "--out") o.out_ddc = next();
            else if (a == "--decode") o.decode_ddc = next();
            else if (a == "--tile-id") o.tile_id = next();
            else if (a == "--max-rows") o.max_rows = std::stoi(next());
            else if (a == "--overlap") o.overlap = std::stoi(next());
            else if (a == "--windowed") o.windowed = true;
            else if (a == "--s1") o.s1 = true;
            else if (a == "--p0") o.p0 = true;
            else if (a == "--fanout") o.fanout = true;
            else if (a == "--lane-major") o.lane_major = true;
            else if (a == "--threads") o.threads = std::stoi(next());
            else if (a == "--prefetch") o.prefetch = true;
            else if (a == "--neon") o.normalization_method = ddc::NormalizationMethod::NEON;
            else if (a == "--hw-norm") o.normalization_method = ddc::NormalizationMethod::Hardware; // TODO add exclusive hw / neon (hw should not silently win)
            else if (a == "--entropy") o.entropy = true;
            else if (a == "--hw-entropy") o.entropy_method = ddc::EntropyMethod::Hardware;
            else if (a == "--power") o.power = true;
            else if (a == "--trace") o.trace_out = next();
            else if (a == "--json") { o.json = true; o.json_report_file = next(); }
            else if (a == "--verbose") o.verbose = true;
            else if (a == "-h" || a == "--help") { std::printf("%s\n", USAGE); return 0; }
            else if (a == "--neon-check") {
                std::printf("neon log/exp max rel err vs libm: %.3e\n", ddc::neon_math_maxrelerr());
                return 0;
            }
            else throw std::runtime_error("unknown argument: " + a);
        }

        const bool decoding = !o.decode_ddc.empty();
        if (o.manifest.empty() && !o.xmodel.empty())
            o.manifest = o.xmodel.parent_path() / "manifest.json";
        if (o.tile_id.empty() && !o.tile.empty()) o.tile_id = o.tile.stem().string();

        const bool missing = o.xmodel.empty() || o.params.empty() || o.out_ddc.empty() ||
                             (decoding ? o.decode_ddc.empty() : o.tile.empty());
        if (missing) {
            std::fprintf(stderr, "%s\n", USAGE);
            return 2;
        }
        if (o.prefetch && (decoding || !o.windowed))
            throw std::runtime_error("--prefetch requires --windowed compression");
        if (o.fanout && !o.p0)
            throw std::runtime_error("--fanout is a --p0 modifier (add --p0)");
        if (o.fanout && o.s1)
            throw std::runtime_error("--fanout excludes --s1 (both contend for the same 3 DPU cores)");
        if (!o.trace_out.empty() && !o.fanout)
            throw std::runtime_error("--trace records the per-lane fan-out timeline (add --fanout)");
        if (o.lane_major && !o.fanout)
            throw std::runtime_error("--lane-major is a --fanout allocation baseline (add --fanout)");
        if (o.entropy_method == ddc::EntropyMethod::Hardware && decoding)
            throw std::runtime_error("--hw-entropy is an encoder (compress only); decode always uses the CPU rANS");
        if (o.entropy_method == ddc::EntropyMethod::Hardware && o.s1)
            throw std::runtime_error("--hw-entropy excludes --s1 (stage_ga_s1 does not produce the int8 g_a outputs)");
        if (o.json && o.json_report_file.empty())
            throw std::runtime_error("--json needs a report file path");

        const ddc::StreamResult r =
            decoding ? ddc::stream_decode_ddc(o)
                     : (o.p0 ? ddc::stream_compress_tile_p0(o) : ddc::stream_compress_tile(o));

        if (o.json) {
            r.to_json(o.json_report_file);
            std::printf("json report -> %s\n", o.json_report_file.c_str());
        }

        if (decoding) {
            std::printf("stream_pipeline decode: %d patches -> %s (%llu B)\n", r.n_patches,
                        o.out_ddc.string().c_str(), static_cast<unsigned long long>(r.file_bytes));
        } else {
            const double thr = r.t_total_ms > 0 ? r.n_patches * 1000.0 / r.t_total_ms : 0.0;
            const char* mode = o.p0 ? (o.fanout ? "p0+fanout" : "p0") : (o.s1 ? "s1" : "seq");
            std::printf(
                "stream_pipeline [%s%s]: %d patches (%d x %d) | bpp=%.4f | %.2f patch/s | total=%.1f s\n",
                mode, (o.p0 && o.s1) ? "+s1" : "", r.n_patches, r.grid_a, r.grid_r, r.bpp, thr,
                r.t_total_ms / 1000.0);
            if (o.p0)
                std::printf("  [%s] threads=%d ; read=%.1f write=%.1f ms (compute stages overlapped)\n",
                            o.fanout ? (o.lane_major ? "fanout/lane-major" : "fanout/pinned") : "p0",
                            o.threads, r.t_read_ms, r.t_write_ms);
            else {
                std::printf("  timing(ms): read=%.1f patchify=%.1f normalize=%.1f dpu=%.1f "
                            "entropy=%.1f write=%.1f\n",
                            r.t_read_ms, r.t_patchify_ms, r.t_normalize_ms, r.t_dpu_ms,
                            r.t_entropy_ms, r.t_write_ms);
                // dpu= and entropy= above, split per stage_* call, named as benchmark_hardware's
                // StageTimer labels. g_a+h_a+h_s = dpu; eb_compress+eb_decompress+gc_compress =
                // entropy. h_* and the gc/eb_decompress stages are 0 for FP/ResFP. Only the
                // sequential path measures this; stream_benchmark.py serializes it.
                // %.3f, not the %.1f above: these are the serialized ones, and the smallest
                // (eb_compress/eb_decompress) are ~0.1 ms/patch, so the extra digits keep the
                // per-stage sums exact rather than merely close.
                // Stages that never ran (unset optional) print as 0
                std::printf("  dpu-split(ms): g_a=%.3f h_a=%.3f h_s=%.3f\n", r.t_ga_ms.value_or(0.0),
                            r.t_ha_ms.value_or(0.0), r.t_hs_ms.value_or(0.0));
                std::printf("  entropy-split(ms): eb_compress=%.3f eb_decompress=%.3f "
                            "gc_compress=%.3f\n",
                            r.t_eb_compress_ms.value_or(0.0), r.t_eb_decompress_ms.value_or(0.0),
                            r.t_gc_compress_ms.value_or(0.0));
            }
            // Per-lane placement diagnosis: g_a ms/call vs the 1-lane solo — ~1.0x = clean (own core),
            // >~1.25x = that lane's g_a is queued behind another on a shared core. Uniform inflation is
            // NOT a DDR roof: 3 g_a on one core (--lane-major) looks the same; the absolute ratio to
            // solo tells them apart (docs/onboard_pipeline.md §11-N1).
            if (o.fanout)
                for (const auto& L : r.lane_perf) {
                    const double n = L.patches > 0 ? static_cast<double>(L.patches) : 1.0;
                    std::printf("  [lane %d] patches=%ld | g_a=%.2f ms/patch (%.2f/call) "
                                "h_a=%.3f h_s=%.3f norm=%.2f entropy=%.2f (ms/patch)\n",
                                L.lane, L.patches, L.ga_ms / n, L.ga_ms / (2.0 * n),
                                L.ha_ms / n, L.hs_ms / n, L.normalize_ms / n, L.entropy_ms / n);
                }
            if (o.prefetch)
                std::printf("  [prefetch] row-block N+1 read overlapped with compress of N\n");
            if (r.power_ok) {
                std::printf("  [power] %.2f W (MPSoC) | %.1f J | %.4f J/patch\n", r.avg_power_w,
                            r.energy_j, r.n_patches > 0 ? r.energy_j / r.n_patches : 0.0);
                if (!r.power_groups.empty()) {  // per-rail-group mean W: PL/PS/DPU_fabric/PS_compute/MGT/MPSoC
                    std::printf("  [power-groups]");
                    for (const auto& [name, watts] : r.power_groups)
                        std::printf(" %s=%.3f", name.c_str(), watts);
                    std::printf("\n");
                }
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "stream_pipeline error: %s\n", e.what());
        return 1;
    }
    return 0;
}
