#!/usr/bin/env python3
"""score_norm_compare.py — score the normalization-method comparison (linear / NEON / hw) against
the input tile.

``scripts/fpga/stream_norm_compare.sh`` leaves ``<method>.ddc`` + ``<method>_recon.npy`` (per-patch
linear amplitude) in ``results/norm_compare/``. For each method this stitches the patches back into
the full tile (``stitch_ddc.stitch``) and scores it with ``stitch_ddc.score_arrays`` against the
tile amplitude ``sqrt(re² + im²)`` of the int16 input tile. Metrics are linear amplitude, clipped to
``AMP_LIN_99`` (project convention).

The reference is the *noisy* (speckled) input amplitude, not a clean GT — absolute PSNR is
therefore low by design; the informative number is the spread between methods. Each non-reference
method is also scored against the reference method's reconstruction (``--ref-method``).

    python scripts/evaluation/score_norm_compare.py
    python scripts/evaluation/score_norm_compare.py --dir results/norm_compare \
        --tile data/stream_tile_1k_i16.npy --out results/norm_compare/scores.json
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import rootutils

root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.evaluation.stitch_ddc import score_arrays, stitch  # noqa: E402
from src.utils.constants import AMP_LIN_99  # noqa: E402

METHODS = ["linear", "neon", "hw"]


def tile_amplitude(tile_path: Path) -> np.ndarray:
    """Load an int16 ``[H, W, 2]`` (re, im) tile and return its ``[H, W]`` float32 amplitude."""
    t = np.load(tile_path)
    if t.ndim != 3 or t.shape[2] != 2:
        raise ValueError(f"{tile_path}: expected [H, W, 2] (re, im), got {t.shape}")
    return np.hypot(t[..., 0].astype(np.float32), t[..., 1].astype(np.float32))


def score_pair(recon: np.ndarray, ref: np.ndarray) -> dict:
    """``score_arrays`` that tolerates a bit-identical pair (after the ``AMP_LIN_99`` clip, which
    is what the metrics use): MSE = 0 would make ``psnr`` raise a math domain error, so report the
    exact limit (PSNR = inf, SSIM = 1) plus the unclipped max |diff| for context."""
    lim = np.float32(AMP_LIN_99)
    if np.array_equal(np.minimum(recon, lim), np.minimum(ref, lim)):
        return {
            "psnr": float("inf"),
            "ssim": 1.0,
            "mse": 0.0,
            "max_abs_diff_unclipped": float(np.abs(recon - ref).max()),
        }
    return score_arrays(recon, ref)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dir", default="results/norm_compare", help="dir with <method>.ddc/_recon.npy")
    ap.add_argument("--tile", default="data/stream_tile_1k_i16.npy", help="int16 [H,W,2] input tile")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--ref-method", default="linear", help="method used as cross-method reference")
    ap.add_argument("--out", help="write all scores as JSON here")
    args = ap.parse_args()

    d = root / args.dir
    methods: List[str] = args.methods
    if args.ref_method not in methods:
        raise ValueError(f"--ref-method {args.ref_method!r} not in --methods {methods}")

    amp = tile_amplitude(root / args.tile)

    for m in methods:
        for p in (d / f"{m}.ddc", d / f"{m}_recon.npy"):
            if not p.exists():
                raise FileNotFoundError(p)

    # Stitching and scoring are numpy/scipy-bound and release the GIL: run them in parallel.
    with ThreadPoolExecutor() as ex:
        stitched = ex.map(lambda m: stitch(str(d / f"{m}.ddc"), str(d / f"{m}_recon.npy"))[0], methods)
        recon: Dict[str, np.ndarray] = dict(zip(methods, stitched))

        jobs = []  # (method, ref label, future)
        for m in methods:
            jobs.append((m, "tile", ex.submit(score_pair, recon[m], amp)))
            if m != args.ref_method:
                ref = args.ref_method
                jobs.append((m, ref, ex.submit(score_pair, recon[m], recon[ref])))
        results: Dict[str, dict] = {m: {} for m in methods}
        for m, ref, fut in jobs:
            results[m]["vs_" + ref] = fut.result()

    print(f"{'method':<8} {'ref':<8} {'PSNR dB':>9} {'SSIM':>8} {'MSE':>12}")
    for m, per_ref in results.items():
        for ref, s in per_ref.items():
            print(f"{m:<8} {ref[3:]:<8} {s['psnr']:>9.3f} {s['ssim']:>8.4f} {s['mse']:>12.4f}")

    if args.out:
        Path(root / args.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
