# Stream sweep plot colours

Colour legend for the thread-sweep figures produced by
`scripts/evaluation/plot_stream_sweep.py` (`sweep_throughput`, `sweep_time`,
`sweep_time_stages`, `sweep_psnr_gap`).

## Norm backend colours

| Colour | Hex | Norm backend | Meaning |
| --- | --- | --- | --- |
| Blue | `#1f77b4` | `hw-norm` | LogNorm on the FPGA fabric (`--hw-norm`) |
| Red | `#d62728` | `linear` | Plain linear normalisation (no flag) |
| Green | `#2ca02c` | `neon` | NEON SIMD normalisation on the CPU (`--neon`) |
| Purple | `#9467bd` | — | Unused by the current sweep; reserved for a 4th backend |

## How the colours are assigned

- Colours are assigned by position in the sorted list of norm names
  (`color_map` in `plot_stream_sweep.py`), and `load()` sorts the CSV
  alphabetically by norm name before that.
- The backend list comes from `norm_method` in `scripts/fpga/sweep_stream_remote.py`.
- If a backend is added, renamed, or removed, the colours of the others can shift.
  Re-check this table after any change to that list.

## Other encodings

- Colour encodes the norm backend. Linestyle and marker encode the model
  (`-` / `o`, `--` / `s`, `:` / `^`, `-.` / `D`), in the order models appear in the CSV.
- The reference backend in PSNR-gap plots defaults to `neon` (`--reference`).
- `sweep_speedup` is a heatmap with its own diverging map: red below 1.0x, neutral grey at 1.0x,
  blue above, relative to the `--reference` norm with the `cpu` entropy coder at the same thread count.
- `sweep_bottleneck`: bars keep the norm-backend colour (no hatch; the x labels name the entropy
  coder). Stage markers are black, shape = stage (LogNorm triangle, g_a diamond, Entropy square,
  h_a pentagon, h_s hexagon); the binding (lowest) stage is filled, the others hollow.
