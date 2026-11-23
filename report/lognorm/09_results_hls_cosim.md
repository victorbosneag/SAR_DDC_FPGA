# Results: HLS compile and co-simulation reports

Source: `results/{auto_burst_length_16,auto_burst_length_64,manual_burst_length_64}/` (each holds `hls_compile.rpt`,
`hls_cosim.rpt`, `hls_cosim_fifo_size.rpt`, `v++_compile_log-norm_guidance.html`). Target `xczu9eg-ffvb1156-2-e`, Vivado IP flow.
Latency conversion: cycles / clock (computed with Python); the 300 MHz column uses the `hls_config.cfg` clock.

## RTL co-simulation

| Variant                 | Verilog co-sim | Total execution time (cycles) | at 300 MHz (ms) |
|-------------------------|----------------|-------------------------------|-----------------|
| auto burst, length 16   | Pass           | 32 896                        | 0.1097          |
| auto burst, length 64   | Pass           | 32 942                        | 0.1098          |
| manual burst, length 64 | Pass           | 32 941                        | 0.1098          |

## AXI master interface (from `hls_compile.rpt`)

| Variant   | Port          | Data width    | Address width | Max read burst | Max write burst | Outstanding reads / writes | BRAM estimate |
|-----------|---------------|---------------|---------------|----------------|-----------------|----------------------------|---------------|
| auto 16   | `m_axi_gmem0` | 128           | 64            | 16             | 16              | 16 / 16                    | 8             |
| auto 64   | `m_axi_gmem0` | 128           | 64            | 64             | 64              | 16 / 16                    | 16            |
| manual 64 | `m_axi_gmem0` | n/a in report | n/a           | n/a            | n/a             | n/a                        | 16            |

The manual-64 report lists the interface table with empty fields except the BRAM estimate.

## FIFO sizing (from `hls_cosim_fifo_size.rpt`)

Same result in all three variants: FIFO `out_patch_c_U` user depth 4, smallest suggested depth 2, not on a deadlock path,
"module total executing time has no change" after sizing. The stream depth of 2 in `log_norm_top.cpp` follows this suggestion.

Resource and timing-slack tables are in each `hls_compile.rpt`; they were not extracted into this write-up.

## Float packing: 32-bit word (v0.2) vs 128-bit word (v1.0)

Source: `git show bc875d7` (the commit that introduced 128-bit words; v0.2 is the parent design), `hls/src/log_norm_top.cpp`
(current), and the host timings in `08_results_kernel_benchmark.md`. No HLS or co-simulation report exists in `results/` for v0.2
or v1.0, so the beat counts below are taken from the code, not from a report.

### Design difference

| Item | v0.2 | v1.0 and later |
| --- | --- | --- |
| Port type | `const float*` / `float*` | `const ap_uint<128>*` / `ap_uint<128>*` |
| AXI data width | 32 bit (inferred from `float`, not read from a report) | 128 bit (`m_axi_gmem0`, `hls_compile.rpt`) |
| Floats per AXI beat | 1 | 4 (bits `[32i+31:32i]`, `i` = 0..3, via `unpack_f32_128bit` / `pack_f32_128bit`) |
| Beats per 256 x 256 complex patch, per direction | 131 072 | 32 768 |
| Loop | one float per iteration, no pipeline or unroll pragma | one word per iteration, `PIPELINE II=1`, four `hls::log` unrolled |
| `N` passed to the kernel | float count | float count (loop runs `N/4` words) |
| C-sim `depth` pragma | 131 072 | 32 768 |
| IP description (`hls_config.cfg`) | "float32 w/ no unroll & no optimization" | "float32 w/ unroll x4; reads 128bit wide words" |

Packing is bit-exact reinterpretation: a union converts between `uint32_t` and `float`, so no numeric conversion occurs.
The same `log(x*x + EPS)` and affine normalisation are applied to each of the four lanes. Later versions add the load/compute/write
dataflow on top of this packing (see `02_hls_kernel.md`).

### Beat counts and measured time

Beat counts follow from the code (float count / floats per beat). The timing row is from `08_results_kernel_benchmark.md`.

| Quantity | v0.2 (250 MHz) | v1.0 (250 MHz) |
| --- | --- | --- |
| Beats per direction per patch | 131 072 | 32 768 |
| Measured host time per patch (ms) | 2.221 | 0.997 |

Numerical output is unchanged by the packing: both versions have identical differences to the CPU result (bit_diffs 59 499.8 vs
CPU scalar and 69 196.6 vs CPU NEON on the 8-patch files, max abs diff 1.788e-07; see `08_results_kernel_benchmark.md`).
