# Provenance and open items

## Where each number comes from

| Content | Source |
| --- | --- |
| Kernel source, pragmas, clock | `hls/src/log_norm_top.cpp`, `hls/log-norm/hls_config.cfg` (read) |
| Class structure, slot constants | `inference_cpp/src/hls_kernel/*` (read) |
| Yocto layer | `yocto/2025.2/sources/meta-local/*`, `yocto/2025.2/build/conf/local.conf` (read) |
| Build commands, rebuild rules | `yocto/BUILD_LOCAL.md` (its author notes some commands are reconstructed, not re-run) |
| PL design, port wiring, timing, `psu_init` widths | `yocto/HANDOFF_board_architecture.md`, `dpu_core2_hang_prompt.md` (quoted, not re-measured) |
| Per-patch timing and differences | `results/bench_lognorm_*.json` (aggregated with Python) |
| Co-simulation numbers | `results/*_burst_length_*/hls_cosim*.rpt`, `hls_compile.rpt` |
| Norm equivalence | `results/norm_compare/scores.json` |
| Streaming sweep | `results/stream_sweep/20261120_022803/sweep.csv` |

Cycle-to-time conversions and aggregates were computed with Python.

## Unverified or unknown

* **Version mapping.** Which change belongs to v1.1 and v1.2 is inferred from commit order and file names, not recorded together.
* **Platform of the measurements.** The streaming sweep (`11_results_stream_sweep.md`) ran on the Yocto image (stated by the author). The `bench_lognorm_*.json` and `norm_compare` files do not record the image, so their platform is not established. None of the result files record the DPU core count in the bitstream.
* **`bench_lognorm_v1.0_300mhz.json`.** Marked broken by the author; excluded from comparisons. Cause not documented here.
* **Kernel clock of the benchmark files.** Taken from the file names only.
* **HP0 coherence.** Not established (`HANDOFF_board_architecture.md`, open point E).
* **DMA buffer size.** `HANDOFF_board_architecture.md` states 4 MiB; the current `udmabuf.dtsi` has 16 MiB. The newer value is
  documented in `03_dma_buffers.md`.
* **Missing doc.** `docs/lognorm_vivado_flow.md` is referenced by `CLAUDE.md` but does not exist in `docs/` in the current tree.
* **HLS resource utilisation and timing slack** are in `hls_compile.rpt` but were not extracted.
* **Power and energy.** No measurements: `power_ok` is False in the sweep.
* **Uncommitted state.** At session start `git status` showed `inference_cpp/src/hls_kernel/LogNorm.cpp` modified and `inference_cpp/cmake/VitisDriver.cmake` and `inference_cpp/src/hls_kernel/vitis/` untracked, so the described code may differ from the last commit.
