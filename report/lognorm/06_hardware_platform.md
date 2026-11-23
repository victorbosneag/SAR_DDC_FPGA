# Hardware platform (PL design)

Vivado project: `~/Documents/Uni/Thesis/log_norm_zcu102/` (block design `design_1`). Part `xczu9eg-ffvb1156-2-e` on a ZCU102.
Exported as `yocto/hw/zcu102_dpu.xsa` and converted to a System Device Tree in `yocto/hw/sdt/`.
Facts below come from `yocto/HANDOFF_board_architecture.md` and `dpu_core2_hang_prompt.md` (both read from files, not re-measured here).

## Blocks

| Block | Configuration | Address (PS view) |
| --- | --- | --- |
| DPUCZDX8G v4.1 | B4096 x 3 cores, 300 MHz (`pl_clk0` = 299.97 MHz), RAM usage low, target version 1.4.1, M-AXI HP width 128 | `0x5_0000_0000`, 16 MiB, IRQ SPI 89/90/91 |
| `hls_log_norm` v1.2 | AXI-Lite control, AXI master on HP0, no interrupt used | `0xA000_0000`, 64 KiB |

Earlier design `design_1_exp` (stock-image bring-up): two DPU cores plus LogNorm; documented in `docs/lognorm_vivado_flow.md`
as referenced by `CLAUDE.md` (that file is not present in `docs/` in the current tree).

## PS port assignment

| Master | PS slave port |
| --- | --- |
| LogNorm `m_axi_gmem0` | HP0 |
| DPU core 0 DATA0 / DATA1 | HP1 / HP2 |
| DPU core 1 DATA0 / DATA1 | HP3 / HPC1 |
| DPU core 2 DATA0 + DATA1 | SmartConnect `smc_dpu2` to HPC0 |
| DPU instruction ports (all cores) | SmartConnect `smc_instr` to S_AXI_LPD |

The LogNorm DMA buffers are non-coherent (no `dma-coherent` in the DT), which matches use of a non-coherent HP port; whether
the HP0 path is coherent is not established in the source documents (`HANDOFF_board_architecture.md`, open point E).

## PS fabric width

`psu_init.c` from the SDT sets AFIFM0 and AFIFM6 fabric width to 32 bit (field value 2) while the S_AXI ports in the XSA are
128 bit. A patch `yocto/hw/psu_init-afifm0-128.patch` changes the AFIFM0 read and write width fields from `0x2` to `0x0`
(128 bit). Source: the patch file itself and `dpu_core2_hang_prompt.md`.

## DPU core 2 hang

Status: **closed.** Core 2 previously hung (`dpu_core2_hang_prompt.md` documents the symptom and the hypotheses investigated); the
issue is resolved and the streaming sweep (`11_results_stream_sweep.md`) completed with up to 12 threads on the Yocto image. The
root cause and fix are not recorded in this write-up.

## Timing

Routed timing summary quoted in `dpu_core2_hang_prompt.md` for `impl_spread_high`: WNS +0.045 ns, WHS +0.010 ns, TNS 0
(report dated 11-08; the bitstream was rewritten on 11-10).

## Export chain

```text
Vivado (write_hw_platform -include_bit) -> zcu102_dpu.xsa -> sdtgen -> hw/sdt/ -> Yocto sdt-artifacts recipe -> boot.bin
```

See `07_yocto_config.md`.
