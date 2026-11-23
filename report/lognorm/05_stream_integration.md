# Integration in the streaming pipeline

## Selection

`stream_pipeline --hw-norm` sets `NormalizationMethod::Hardware` (`inference_cpp/src/stream/main_stream.cpp`). The other values
are linear (default) and `--neon`. A source comment records that the hardware and NEON flags are not mutually exclusive in the
parser and that hardware currently takes priority (a TODO in the code).

## Per-lane slots

With `--p0 --fanout`, each worker thread (lane) uses its own DMA slot, so a lane writes its patch into its slot, calls
`LogNorm::run(H, W, slot)`, and reads the result from the same slot. `stream_pipeline.cpp` throws if
`--threads` exceeds the number of slots (`SLOT_CNT_MAX = 12`).

Related commits (newest first):

| Commit | Change |
| --- | --- |
| `41f34c2` | `SLOT_CNT_MAX` 8 to 12 |
| `2a180b2` | `stream_compress_tile_p0` supports multiple lanes on the hardware kernel using DMA-buffer slots |
| `b9ac28d` | `make_patch_state` takes slot-based memory resources |
| `1edf2cd` | each `LogNorm` owns a memory resource per slot of each DMA buffer |
| `9bf7849` | benchmark uses `LogNormCore` and `DMABuffer` directly to remove a redundant `memcpy` |
| `4df744c` | `LogNormCore` introduced for direct DMA access |
| `52b2a7b` | `LogNorm` wraps the PL driver and `DMABuffer` |

## Benchmark path

`inference_cpp/src/benchmark/bench_pipeline.cpp` binds a `hw_normalize_` callback (`hw->run(H, W, slot)`) for the hardware
method and calls it per patch.

## Run command used for the sweep

From `results/stream_sweep/*/…/sweep.csv` (`enc_flags` column):

```text
stream_pipeline ... --p0 --fanout --windowed --prefetch --entropy --overlap 2 --threads <N> [--hw-norm | --neon | (linear)]
```
