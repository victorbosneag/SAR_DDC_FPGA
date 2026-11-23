# Results: full-tile streaming sweep

Source: `results/stream_sweep/20261120_022803/sweep.csv` (36 runs; per-run folders hold `run.ddc`, `run_encode.json`, `run_meta.json`,
`run_scores.json`; plots `sweep_*.png/svg` in the same folder). Tile: 1089 patches (33 x 33 grid). Models: `FP-relu_s0_L1000_pt_opt`
and `ResFP-relu_s0_L1000_pt_opt`. Encoder flags:
`--p0 --fanout --windowed --prefetch --entropy --overlap 2 --threads N` plus `--hw-norm`, `--neon`, or nothing (linear).
Platform: Yocto image (AMD EDF 2025.2, see `07_yocto_config.md`).
`power_ok` is False in every run (no power data).

Columns are the CSV names: `t_total_ms` wall time of the run; `lane_norm_ms_max` = `lane_normalize_ms_max` (largest per-lane summed normalisation time); `tput_normalize_pps` = normalisation-stage throughput in patches/s as written by the sweep; `tput_ga_pps` = g_a stage throughput in patches/s.

## FP-relu_s0_L1000_pt_opt

| Norm | Threads | t_total (ms) | lane_norm_ms_max | tput_normalize_pps | tput_ga_pps |
| --- | --- | --- | --- | --- | --- |
| linear | 1 | 27575 | 9805.4 | 111.1 | 100.0 |
| linear | 3 | 10341 | 3318.1 | 330.9 | 280.2 |
| linear | 6 | 7403 | 2170.5 | 509.6 | 405.4 |
| linear | 8 | 6953 | 2055.2 | 545.6 | 452.7 |
| linear | 10 | 6826 | 2088.7 | 555.9 | 463.3 |
| linear | 12 | 6852 | 2061.1 | 550.0 | 477.2 |
| neon | 1 | 21898 | 4062.4 | 268.1 | 99.9 |
| neon | 3 | 8487 | 1381.3 | 803.0 | 276.7 |
| neon | 6 | 6185 | 872.4 | 1303.9 | 394.6 |
| neon | 8 | 5969 | 799.3 | 1469.8 | 397.3 |
| neon | 10 | 5932 | 749.3 | 1620.5 | 387.5 |
| neon | 12 | 5860 | 705.7 | 1747.4 | 376.4 |
| hw-norm | 1 | 18367 | 464.2 | 2345.8 | 99.1 |
| hw-norm | 3 | 7357 | 187.9 | 6097.4 | 276.3 |
| hw-norm | 6 | 5680 | 192.4 | 6449.2 | 380.3 |
| hw-norm | 8 | 5545 | 194.4 | 7266.7 | 369.4 |
| hw-norm | 10 | 5536 | 183.8 | 7675.6 | 353.3 |
| hw-norm | 12 | 5504 | 160.3 | 8449.1 | 337.2 |

## ResFP-relu_s0_L1000_pt_opt

| Norm | Threads | t_total (ms) | lane_norm_ms_max | tput_normalize_pps | tput_ga_pps |
| --- | --- | --- | --- | --- | --- |
| linear | 1 | 92592 | 9793.0 | 111.2 | 14.3 |
| linear | 3 | 31968 | 3299.1 | 331.8 | 42.5 |
| linear | 6 | 26436 | 1684.7 | 652.8 | 48.3 |
| linear | 8 | 26604 | 1716.1 | 857.1 | 47.0 |
| linear | 10 | 26683 | 1149.0 | 1074.3 | 46.2 |
| linear | 12 | 26675 | 887.1 | 1279.6 | 45.7 |
| neon | 1 | 86900 | 4055.9 | 268.5 | 14.3 |
| neon | 3 | 30081 | 1362.5 | 806.7 | 42.4 |
| neon | 6 | 26311 | 684.1 | 1611.1 | 46.4 |
| neon | 8 | 26077 | 689.8 | 2135.3 | 45.7 |
| neon | 10 | 26564 | 476.4 | 2668.9 | 45.2 |
| neon | 12 | 26532 | 358.7 | 3177.1 | 44.9 |
| hw-norm | 1 | 83292 | 459.8 | 2368.5 | 14.3 |
| hw-norm | 3 | 28910 | 171.5 | 6791.1 | 42.4 |
| hw-norm | 6 | 26299 | 90.1 | 12210.0 | 45.4 |
| hw-norm | 8 | 26395 | 92.2 | 16280.0 | 44.9 |
| hw-norm | 10 | 26468 | 64.2 | 19838.9 | 44.6 |
| hw-norm | 12 | 26542 | 53.2 | 23227.8 | 44.4 |

## Quality and size

Values are identical across thread counts. Across norm methods they are identical except the ResFP NEON PSNR (14.00519724 dB vs 14.00519689 dB for linear and hw-norm); FP is identical for all methods. `file_bytes` is identical for all runs of a model.

| Model | PSNR vs tile (dB) | SSIM | file_bytes | bpp |
| --- | --- | --- | --- | --- |
| FP | 14.343 | 0.2386 | 17620723 | 1.9732 |
| ResFP | 14.005 | 0.2419 | 16319242 | 1.8273 |
