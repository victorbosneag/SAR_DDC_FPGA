# Results: kernel benchmark (per-patch)

Source: `results/bench_lognorm_*.json`. Patch size 256 x 256 (complex float32). `ms_per_patch` is the mean time per patch for each
implementation; `hw_vs_cpu_*` fields compare the hardware output to the CPU output elementwise (`bit_diffs` = number of floats whose bit pattern differs out of 131 072 per patch).
The board and image used per file are not recorded in the files (see `12_provenance_and_open_items.md`).

## Timing

| File | Kernel clock | Patches | CPU scalar (ms) | CPU NEON (ms) | HLS kernel (ms) |
| --- | --- | --- | --- | --- | --- |
| `bench_lognorm_v0.2_250mhz.json` | v0.2 / 250 MHz | 8 | 8.943 | 3.652 | 2.221 |
| `bench_lognorm_v1.0_250mhz_8.json` | v1.0 / 250 MHz | 8 | 8.944 | 3.654 | 1.006 |
| `bench_lognorm_v1.0_250mhz.json` | v1.0 / 250 MHz | 1000 | 8.941 | 3.666 | 0.997 |
| `bench_lognorm_v1.1_300mhz.json` | v1.1 / 300 MHz | 8 | 8.946 | 3.652 | 0.798 |
| `bench_lognorm_v1.2_300mhz.json` | v1.2 / 300 MHz | 8 | 8.939 | 3.653 | 0.800 |

`warmup_passes` per file: v0.2_250mhz=3, v1.0_250mhz_8=3, v1.0_250mhz=3, v1.1_300mhz=3, v1.2_300mhz=3.

Designs excluded from the tables: `bench_lognorm_v1.0_300mhz.json` (broken design, see below).

## Numerical difference, hardware vs CPU

Mean over the patches in each file of the per-patch statistics; `max |diff|` is the largest absolute elementwise difference seen in any patch.

| File | Reference | Mean bit_diffs / 131 072 | Mean of per-patch mean diff | max abs diff |
| --- | --- | --- | --- | --- |
| `v0.2_250mhz` | cpu_scalar | 59499.8 | 2.787e-08 | 1.788e-07 |
| `v0.2_250mhz` | cpu_neon | 69196.6 | 2.946e-08 | 1.788e-07 |
| `v1.0_250mhz_8` | cpu_scalar | 59499.8 | 2.787e-08 | 1.788e-07 |
| `v1.0_250mhz_8` | cpu_neon | 69196.6 | 2.946e-08 | 1.788e-07 |
| `v1.0_250mhz` | cpu_scalar | 59322.0 | 2.845e-08 | 1.788e-07 |
| `v1.0_250mhz` | cpu_neon | 69169.6 | 2.992e-08 | 1.788e-07 |
| `v1.1_300mhz` | cpu_scalar | 59499.8 | 2.787e-08 | 1.788e-07 |
| `v1.1_300mhz` | cpu_neon | 69196.6 | 2.946e-08 | 1.788e-07 |
| `v1.2_300mhz` | cpu_scalar | 59499.8 | 2.787e-08 | 1.788e-07 |
| `v1.2_300mhz` | cpu_neon | 69196.6 | 2.946e-08 | 1.788e-07 |

## Excluded: broken design

`bench_lognorm_v1.0_300mhz.json` (v1.0 built for 300 MHz) is marked broken: its output differs from the CPU result in all 131 072
floats of every patch, with absolute differences up to 1.13 (against at most 1.79e-07 for every other design). It is excluded from the
tables above and from any comparison. Its recorded values are kept here for the record only:

| Quantity | Value |
| --- | --- |
| HLS kernel (ms/patch) | 0.641 |
| bit_diffs / 131 072 | 131 072 (both references) |
| Mean of per-patch mean diff | -7.777e-02 |
| max abs diff | 1.126e+00 |

Selection rule: a design is marked broken when its difference to the CPU result is orders of magnitude above that of the other
designs. No other file meets this.
