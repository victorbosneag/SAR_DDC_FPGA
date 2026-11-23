# Results: end-to-end equivalence of the three normalisation methods

Source: `results/norm_compare/scores.json` (run `20261112_181941`; logs `*_encode.log`, outputs `{linear,neon,hw}.ddc`,
reconstructions `*_recon.npy`). Produced by `scripts/evaluation/score_norm_compare.py`. One tile encoded three times, differing
only in the normalisation method.

## Reconstruction vs original tile

| Method | PSNR (dB) | SSIM | MSE | EPD | seam fraction |
| --- | --- | --- | --- | --- | --- |
| linear | 14.3425163087 | 0.238561 | 10936.1133 | 0.242813 | 0.044895 |
| NEON | 14.3425166965 | 0.238561 | 10936.1123 | 0.242813 | 0.044895 |
| hardware | 14.3425163087 | 0.238561 | 10936.1133 | 0.242813 | 0.044895 |

## Reconstruction vs linear reconstruction

| Method | PSNR (dB) | SSIM | MSE | max abs diff (unclipped) |
| --- | --- | --- | --- | --- |
| NEON | 146.8176 | 1.0 | 6.185e-10 | not recorded |
| hardware | infinity | 1.0 | 0.0 | 0.0 |

## Per-patch kernel vs CPU

See `08_results_kernel_benchmark.md` (bit-level and absolute differences per kernel version).
