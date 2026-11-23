# Hardware LogNorm pipeline: write-up index

Write-up of the hardware log-normalisation (LogNorm) path of the SAR despeckling and compression (DDC) pipeline on the ZCU102.
An HLS kernel in the PL replaces the CPU log-amplitude normalisation. It is fed through physically contiguous DMA buffers and
runs on a custom Yocto (AMD EDF 2025.2) image.

Each file covers one element. Result files only record measurements; they contain no interpretation.

| File | Element |
| --- | --- |
| `01_overview.md` | End-to-end data path, what is replaced, naming contract |
| `02_hls_kernel.md` | HLS kernel `hls_log_norm`: algorithm, interfaces, dataflow, pragmas, version history |
| `03_dma_buffers.md` | u-dma-buf buffers, slot layout, cache maintenance (`DMABuffer`, `LogNorm` slots) |
| `04_driver_stack.md` | Userspace C++ stack: `LogNormDriver`, `LogNormCore`, `LogNorm`, `DMABuffer` |
| `05_stream_integration.md` | Use inside `stream_pipeline` (`--hw-norm`, per-lane slots) |
| `06_hardware_platform.md` | PL design (DPU + LogNorm), PS port wiring, SDT export |
| `07_yocto_config.md` | Yocto layer `meta-local`: device tree, modules, image, build flow |
| `08_results_kernel_benchmark.md` | Per-patch latency and numerical difference, kernel versions v0.2 to v1.2 |
| `09_results_hls_cosim.md` | HLS C/RTL co-simulation reports, burst-length variants |
| `10_results_norm_equivalence.md` | End-to-end `.ddc` comparison linear vs NEON vs hardware |
| `11_results_stream_sweep.md` | Full-tile streaming sweep, norm method x threads |
| `12_provenance_and_open_items.md` | Where each number came from; unverified items |

Source locations (repo-relative unless noted): `hls/`, `inference_cpp/src/hls_kernel/`, `diagrams/lognorm_dma_flow.tex`,
`results/`. Yocto tree: `~/Documents/Uni/Thesis/yocto/`.
