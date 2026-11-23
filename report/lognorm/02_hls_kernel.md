# HLS kernel `hls_log_norm`

Source: `hls/src/log_norm_top.cpp`. Config: `hls/log-norm/hls_config.cfg`. Testbench: `hls/tb/log_norm_tb.cpp` (uses `PatchDiff`
from `inference_cpp/src`).

## Toolchain settings

| Setting | Value |
| --- | --- |
| Part | `xczu9eg-ffvb1156-2-e` |
| Flow target | `vivado`, packaged as IP catalog |
| Clock | 300 MHz, uncertainty 27 % |
| Top function | `hls_log_norm` |
| IP display name / version | `log_norm_f32` / 1.2 |
| Co-simulation | `cosim.enable_fifo_sizing=1` |

## Function

Top-level signature: `hls_log_norm(const word* in_patch, ap_uint<128>* out_patch, const int N)`, where `word = ap_uint<128>`
and `N` is the number of float32 elements.

Per 128-bit word (four float32 values) the kernel computes `log(x*x + EPS)` and applies the affine normalisation from
`01_overview.md`, using `hls::log` in single precision. The four lanes are unrolled.

## Structure

Three functions in a `#pragma HLS DATAFLOW` region, connected by two `hls::stream<word>` of depth 2 (the depth was obtained from
co-simulation FIFO sizing):

| Stage | Role | Pragma |
| --- | --- | --- |
| `load` | reads `N/4` words from `in_patch` into the input stream | `PIPELINE II=1` |
| `compute` | unpack 4 floats, `hls::log`, normalise, pack | `PIPELINE II=1`, arrays fully partitioned, inner loop unrolled |
| `write` | writes `N/4` words from the output stream to `out_patch` | `PIPELINE II=1` |

The separate `load` and `write` stages are there so the HLS tool can infer bursts on the AXI master.

## Interfaces

| Port | Interface | Notes |
| --- | --- | --- |
| `in_patch` | `m_axi`, bundle `gmem0`, `offset=slave`, `max_read_burst_length=64` | 128-bit data, 64-bit address, address register on AXI-Lite |
| `out_patch` | `m_axi`, bundle `gmem0`, `offset=slave`, `max_write_burst_length=64` | same bundle as the input |
| `N` | `s_axilite` | element count |
| `return` | `s_axilite` | `ap_start`, `ap_done`, `ap_idle` control |

Both pointers share one AXI master (`gmem0`). The kernel has no interrupt line in use; completion is polled.
`depth=32768` on the pointers is the C-simulation depth: 32768 words of 16 B is 524 288 B, one 256 x 256 complex float32 patch.

## Version history

Mapping of version to change is inferred from `git log` order and the `results/bench_lognorm_*.json` file names (not recorded in one place):

| Version | Change |
| --- | --- |
| v0.2 | first working kernel, 250 MHz |
| v1.0 | 128-bit wide words (`ap_uint<128>`, 4 floats per beat; detail in `09_results_hls_cosim.md`), 250 MHz build and 300 MHz build; the 300 MHz build is broken (wrong output, see `08_results_kernel_benchmark.md`) |
| v1.1 | streams between load/compute/write to allow inferred bursting |
| v1.2 | burst length 64 (`max_read_burst_length` / `max_write_burst_length`), 300 MHz |

Burst-length variants (auto 16, auto 64, manual 64) have co-simulation reports, see `09_results_hls_cosim.md`.
