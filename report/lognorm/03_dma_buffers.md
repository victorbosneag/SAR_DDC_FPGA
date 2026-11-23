# DMA buffers

The HLS kernel is an AXI master and addresses DDR by physical address, so its buffers must be physically contiguous and
known to userspace. They are provided by the `u-dma-buf` kernel module (ikwzm/udmabuf v5.7.0).

## Device-tree definition

`meta-local/recipes-bsp/device-tree/files/udmabuf.dtsi` (under `&amba_pl`):

| Node           | `compatible`      | `device-name`  | `size`               |
|----------------|-------------------|----------------|----------------------|
| `log_norm_in`  | `ikwzm,u-dma-buf` | `log_norm_in`  | `0x1000000` (16 MiB) |
| `log_norm_out` | `ikwzm,u-dma-buf` | `log_norm_out` | `0x1000000` (16 MiB) |

No `dma-coherent` property: the buffers are non-coherent, so userspace performs explicit cache maintenance. The size comment
in the file requires `size >= ddc::IMAGE_SIZE^2 * 8` bytes.

## Sysfs and device interface

Per buffer, under `/sys/class/u-dma-buf/<name>/`:

| Attribute                  | Use in `DMABuffer`                                  |
|----------------------------|-----------------------------------------------------|
| `phys_addr`                | read once; passed to the kernel's address registers |
| `size`                     | read once                                           |
| `sync_offset`, `sync_size` | select the byte range for the next cache operation  |
| `sync_direction`           | `0` bidirectional, `1` to device, `2` from device   |
| `sync_for_device`          | write `1` to clean caches before the PL reads       |
| `sync_for_cpu`             | write `1` to invalidate caches before the CPU reads |

`/dev/<name>` is opened `O_RDWR` and mapped with `mmap(PROT_READ|PROT_WRITE, MAP_SHARED)`; the file descriptor is closed
after mapping.

## Direction policy

`LogNorm` creates the input buffer as `ToDevice` and the output buffer as `FromDevice`. `DMABuffer` throws a `logic_error` for
`sync_for_device` on a `FromDevice` buffer and for `sync_for_cpu` on a `ToDevice` buffer.

## Partial syncs

`sync_for_device(size, offset)` and `sync_for_cpu(size, offset)` set `sync_size` and `sync_offset` and then trigger the sync. The
values are cached in the object, so a sysfs write happens only when the value changes. Ranges outside the buffer throw.

## Slots

A slot is one maximum-size patch region inside each buffer.

| Constant | Value |
| --- | --- |
| `H_MAX_PATCH`, `W_MAX_PATCH` | 256, 256 |
| `PATCH_SIZE` | 131 072 floats |
| `PATCH_BYTES` | 524 288 B |
| `SLOT_CNT_MAX` | 12 |
| Bytes used per buffer | 6 291 456 B (12 slots) |

Slot `s` occupies byte range `[s*PATCH_BYTES, (s+1)*PATCH_BYTES)` in both the input and output buffer. The same slot index is used
in both buffers.

Each slot is exposed as a `std::pmr::memory_resource` (`SlotResource`, `in_resource(slot)` / `out_resource(slot)`). Its
`do_allocate` returns the slot base address (throws `bad_alloc` if the request exceeds `PATCH_BYTES`), `do_deallocate` is a
no-op. A `pmr::vector<float>` built on a slot resource therefore lives directly in the DMA buffer, so no copy between a staging
buffer and the DMA buffer is needed.

Cache maintenance is limited to the byte range of the patch actually transferred (`H*W*2*4` bytes), not the whole slot.
