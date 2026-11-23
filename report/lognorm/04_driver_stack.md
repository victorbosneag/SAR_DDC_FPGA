# Userspace driver stack

All code in `inference_cpp/src/hls_kernel/`, namespace `hls_kernel`. Layers from bottom to top:

| Class | File | Responsibility |
| --- | --- | --- |
| Vitis-generated driver | `vitis/xhls_log_norm*.{c,h}` | register map (`XHls_log_norm_*`), UIO variant |
| `LogNormDriver` | `LogNormDriver.{hpp,cpp}` | owns the `XHls_log_norm` handle; configure, start, wait |
| `DMABuffer` | `DMABuffer.{hpp,cpp}` | one u-dma-buf: mmap, phys address, cache sync |
| `LogNormCore` | `LogNormCore.{hpp,cpp}` | one kernel call on caller-provided buffers and offsets (validation, sync, run, sync) |
| `LogNorm` | `LogNorm.{hpp,cpp}` | owns the driver and both buffers; slots; thread serialisation |

## LogNormDriver

* Constructor calls `XHls_log_norm_Initialize(&ip_, uio_name)`; failure throws `runtime_error`.
* `configure(in, out, in_off, out_off, n)` writes `in.phys()+in_off`, `out.phys()+out_off` and `n` (float count) to the IP.
* `start()` throws if the IP is not idle, otherwise sets `ap_start`.
* `wait()` busy-polls `IsDone`.
* The destructor releases the UIO mapping.

The generated driver files are in `inference_cpp/src/hls_kernel/vitis/`; a CMake module `inference_cpp/cmake/VitisDriver.cmake`
manages them (a `vitis_driver.stamp` file sits in that directory). The driver must be regenerated and kept in sync with the
bitstream whenever the IP changes.

## LogNormCore

`operator()(in_dma, out_dma, in_off, out_off, H, W)`:

1. Reject non-positive dimensions or negative offsets (`invalid_argument`).
2. Require both buffers to have the same size (`invalid_argument`).
3. Compute `n_bytes = H*W*2*sizeof(float)`; reject above `UINT32_MAX` and any range beyond the buffer (`out_of_range`).
4. `in_dma.sync_for_device(n_bytes, in_off)`.
5. `drv.configure(...)` with `n = n_bytes / 4` floats.
6. `drv.run()` (start, then poll).
7. `out_dma.sync_for_cpu(n_bytes, out_off)`.

## LogNorm

Constructor: `LogNorm(uio_name, in_buf_name, out_buf_name, H, W)`. It requires both buffers to hold at least
`PATCH_BYTES * SLOT_CNT_MAX` bytes and registers the slot memory resources.

| Method | Behaviour |
| --- | --- |
| `run(H, W, slot=0)` | executes the kernel on slot `slot` (offset `slot*PATCH_BYTES` in both buffers) under `ip_mtx_` |
| `operator()(in, out, H, W)` | copy path: `memcpy` in to slot 0, `run`, `memcpy` out; serialised by `mtx` |
| `in_resource(slot)`, `out_resource(slot)` | `pmr` resources over a slot, for zero-copy use |
| `check_slot(slot)` | range check, `[0, SLOT_CNT_MAX)` |

There is one HLS IP instance. `ip_mtx_` serialises start and wait across threads, so several threads can use different slots
concurrently but the kernel executes one patch at a time.

## Constants (`LogNorm.hpp`)

`UIO_NAME = "lognorm@a0000000"`, `IN_BUF_NAME = "log_norm_in"`, `OUT_BUF_NAME = "log_norm_out"`.
