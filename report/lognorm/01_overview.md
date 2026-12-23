# Overview

## What is replaced

The DDC network input is the log-amplitude, normalised to [0, 1]. For each real and imaginary sample `a` of a patch:

```text
logI = log(a*a + EPS)
norm = (logI - 2*AMP_MIN) / (2*AMP_MAX - 2*AMP_MIN)
```

Constants (`inference_cpp/src/constants.hpp`, single source of truth): `AMP_MIN = 4.605170249938965`,
`AMP_MAX = 10.742239952087402`, `EPS = 1e-2`. Three implementations exist in the streaming pipeline:

| Method | Flag | Where it runs |
| --- | --- | --- |
| Linear (scalar) | default | ARM CPU |
| NEON | `--neon` | ARM CPU, vectorised |
| Hardware | `--hw-norm` | PL, HLS kernel `hls_log_norm` |

## Data path of one hardware call

A patch is `H x W` complex samples stored as interleaved float32 (re, im), i.e. `H*W*2` floats. The maximum patch is
256 x 256, which is 524 288 B.

1. The producer writes the patch into a slot of the `log_norm_in` DMA buffer.
2. `sync_for_device` cleans the CPU cache for that range.
3. The driver writes input address, output address and element count to the kernel over AXI-Lite and sets `ap_start`.
4. The kernel reads the input with AXI bursts, computes, writes the output with AXI bursts.
5. The CPU polls `ap_done`.
6. `sync_for_cpu` invalidates the CPU cache for the output range; the consumer reads the slot in `log_norm_out`.

A sequence diagram of this flow is in `diagrams/lognorm_dma_flow.tex` (compiled PDF next to it).

## Naming contract

Userspace and device tree must agree on these names (`inference_cpp/src/hls_kernel/LogNorm.hpp`):

| Name | Meaning |
| --- | --- |
| `lognorm` | UIO device (`linux,uio-name`; AXI-Lite registers, 64 KiB, address taken from the SDT at build time, see `07_yocto_config.md`) |
| `log_norm_in` | u-dma-buf device, input buffer |
| `log_norm_out` | u-dma-buf device, output buffer |

## Platforms

The code was first brought up on the stock PetaLinux 2022.2 image (kernel 5.15, board `caps-fpga`) with runtime bitstream
and overlay loading. It was then moved to a custom Yocto image (AMD EDF 25.11, kernel 6.12.40-xilinx) with a static device tree
and the bitstream in `BOOT.BIN`. See `07_yocto_config.md`.
