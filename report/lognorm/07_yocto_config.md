# Yocto configuration

Target: AMD EDF 25.11 (Yocto Scarthgap 5.0, manifest `rel-v2025.2`), machine `zcu102-dpu`, image `edf-linux-disk-image`,
kernel `linux-xlnx` 6.12.40-xilinx. Build root `~/Documents/Uni/Thesis/yocto/`. Custom layer: `2025.2/sources/meta-local`
(priority 6, series scarthgap).

## Layer contents

| Path | Purpose |
| --- | --- |
| `conf/machine/zcu102-dpu.conf` | SDT-based machine; reads SDT from `${TOPDIR}/../../hw/sdt`; bitstream `zcu102_dpu.bit` from `sdt-artifacts` |
| `conf/dts/zcu102-dpu/cortexa53-linux.dts` | Linux-domain device tree (generated from the SDT) |
| `recipes-bsp/device-tree/` | adds the LogNorm UIO and u-dma-buf nodes |
| `recipes-kernel/u-dma-buf/u-dma-buf_5.7.0.bb` | out-of-tree module, autoloaded |
| `recipes-kernel/uio-generic-conf/` | modprobe options and autoload for `uio_pdrv_genirq` |
| `recipes-kernel/linux/linux-xlnx_%.bbappend` | autoload `xlnx_dpu` |
| `recipes-extended/images/edf-linux-disk-image.bbappend` | image package list |
| `recipes-vai/` | Vitis AI 3.5 `vart`, `xir`, `unilog`, `target-factory` (local GCC 13 / protobuf fixes) |
| `recipes-core/` | hostname `ZCU102`, network and SSH-key recipes |

## Device tree additions

`device-tree.bbappend` sets `EXTRA_DT_INCLUDE_FILES:append = " udmabuf.dtsi lognorm-uio.dtsi"` so both files are included by
`cortexa53-linux.dts`.

`lognorm-uio.dtsi`:

```dts
&amba_pl {
	lognorm@a0000000 {
		compatible = "generic-uio";
		reg = <0x0 0xa0000000 0x0 0x10000>;
	};
};
```

The UIO name userspace sees is the node name, `lognorm`. `udmabuf.dtsi` defines `log_norm_in` and `log_norm_out`
(16 MiB each, see `03_dma_buffers.md`).

## Kernel modules

| Item | Setting |
| --- | --- |
| `u-dma-buf` | recipe `u-dma-buf_5.7.0.bb`, `SRCREV 90f52b65e882ee86a82915a3893213c8416cc194`, `inherit module`, `KERNEL_MODULE_AUTOLOAD += "u-dma-buf"` |
| `uio_pdrv_genirq` | `/etc/modprobe.d/uio_pdrv_genirq.conf`: `options uio_pdrv_genirq of_id=generic-uio`; `/etc/modules-load.d/uio_pdrv_genirq.conf`: `uio_pdrv_genirq`. Needs `CONFIG_UIO_PDRV_GENIRQ=m` |
| `xlnx_dpu` | in-tree (`CONFIG_XILINX_DPU=m`), `KERNEL_MODULE_AUTOLOAD += "xlnx_dpu"` |

The resulting userspace interface: `/dev/log_norm_in`, `/dev/log_norm_out`, `/sys/class/u-dma-buf/<name>/…`, and a `/dev/uioN`
whose `name` is `lognorm`.

## Image

`edf-linux-disk-image.bbappend` adds: `u-dma-buf uio-generic-conf kernel-module-xlnx-dpu vart xir unilog target-factory opencv
opencv-dev cmake nlohmann-json-dev caps-network caps-ssh-access rsync htop perf`, features `tools-sdk dev-pkgs`, and
empty-password root login. The `u-dma-buf` module is installed by recipe name, not `kernel-module-u-dma-buf` (the latter
resolves to the kernel recipe and `dnf` finds no package).

`local.conf` additions: `MACHINE = "zcu102-dpu"`, `PACKAGECONFIG:remove:pn-vart = "vitis"` (no XRT, no zocl: VART reaches the
DPU through `/dev/dpu`), plus skipped sanity checks for meta-xilinx-standalone, virtualization, security, TPM, RAUC, Mali.

## Boot chain

`boot.bin` (from `xilinx-bootbin`) contains FSBL, PMU firmware, the PL bitstream, TF-A, U-Boot and the device tree. The PL is
therefore programmed, and `psu_init` has run, before Linux starts. There is no runtime `fpga_manager` load, no overlay, and no
per-boot setup script. `boot.bin` is copied by hand as `BOOT.BIN` onto the FAT partition of the SD card.

## Build flow

Local build (workstation): see `yocto/BUILD_LOCAL.md`. Remote build on a server (`halle`): `yocto/halle-build.sh`
with subcommands `check push setup build status log fetch shell`.

```text
bitbake edf-linux-disk-image
```

Rebuild rules from `BUILD_LOCAL.md`:

| Changed | Command, then always `bitbake edf-linux-disk-image` |
| --- | --- |
| `udmabuf.dtsi`, `lognorm-uio.dtsi`, `cortexa53-linux.dts` | `bitbake -c cleansstate virtual/kernel device-tree` |
| New XSA / bitstream / `hw/sdt` | `bitbake -c cleansstate sdt-artifacts` |
| Kernel config, `xlnx_dpu` | `bitbake virtual/kernel` |
| One recipe | `bitbake -c cleansstate <recipe> && bitbake <recipe>` |

Output (`build/tmp/deploy/images/zcu102-dpu/`, copied to `yocto/images/<timestamp>/`): `boot.bin`, `boot.scr`, `Image`,
`system.dtb`, `edf-linux-disk-image-zcu102-dpu.rootfs.wic.{xz,bmap}`. After a PL-only change, copy only `boot.bin` as `BOOT.BIN`.

## Differences from the stock PetaLinux flow

| Item | Stock PetaLinux 2022.2 (kernel 5.15) | Yocto image (kernel 6.12) |
| --- | --- | --- |
| Bitstream | loaded at runtime | in `BOOT.BIN` |
| UIO and u-dma-buf nodes | runtime `.dtbo` overlays | static device-tree nodes |
| `xlnx_dpu` | out-of-tree build, `insmod` | in-tree module, autoload |
| Interrupt workaround | edited base DT (remove `axi-intc`, zocl) | not needed: the SDT has no `axi-intc` or zocl node |
| Buffer size | 4 MiB each (`HANDOFF_board_architecture.md`) | 16 MiB each (current `udmabuf.dtsi`) |
