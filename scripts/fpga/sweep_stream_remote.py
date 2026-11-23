"""python sweep_stream_remote.py

sweep stream_pipeline over model x threads x normalization on the board.

Each combination runs ``run_stream_remote`` into its own run folder under one main results folder:

Re-aggregate an existing sweep without touching the board: ``--aggregate-only <main_dir>``.
"""

import argparse
import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import List

import pandas as pd
import rootutils

root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.fpga.run_stream_remote import run_stream_remote  # noqa: E402

models = ["ResFP-relu_s0_L1000_pt_opt", "FP-relu_s0_L1000_pt_opt"]
thread_count = [1, 3, 6, 8, 10, 12]
norm_method = ["linear", "neon", "hw-norm"]  # stream_pipeline flags: no flag / --neon / --hw-norm

BASE_FLAGS = "--p0 --fanout --windowed --prefetch --entropy --overlap 2"
RUN_LABEL = "run"  # file prefix inside every run folder
RESULTS_ROOT = root / "results/stream_sweep"


def build_flags(thread_cnt: int, norm: str, power: bool) -> str:
    return (BASE_FLAGS + f" --threads {thread_cnt}" +
            (f" --{norm}" if not norm == "linear" else "") +
            (" --power" if power else ""))


def run_name(model: str, threads: int, norm: str) -> str:
    return f"{model}_t{threads}_{norm}"

def model_path(model_name: str) -> str:
    return f"models/{model_name}"


def run_sweep(main_dir: Path, host: str, power: bool) -> None:
    """Run every (model, threads, norm) combination; one run folder each under ``main_dir``."""
    combos = list(product(models, thread_count, norm_method))

    pending: List[Future] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, (model, threads, norm) in enumerate(combos, 1):
            name = run_name(model, threads, norm)
            run_dir = main_dir / name
            run_dir.mkdir(parents=True, exist_ok=False)
            print(f"\n===== [{i}/{len(combos)}] {name} =====", flush=True)
            (run_dir / "run_meta.json").write_text(
                json.dumps({"model": model, "threads": threads, "norm": norm, "power_profile": power}, indent=2)
            )
            pending.append(run_stream_remote(
                RUN_LABEL, enc_flags=build_flags(threads, norm, power), host=host, model=model_path(model),
                out_dir=run_dir, executor=pool,
            ))
            for f in pending:  # fail fast: surface a scoring error before burning more board time
                if f.done():
                    f.result()
        for f in pending:
            f.result()


def _lane_columns(lanes: List[dict]) -> dict:
    """Per-lane columns ``lane<i>_<key>`` for every numeric lane field, plus max/sum/mean across lanes."""
    out = {}
    keys = [k for k in lanes[0] if k != "lane"]
    for lane in lanes:
        i = lane["lane"]
        for k in keys:
            out[f"lane{i}_{k}"] = lane[k]
    for k in keys:
        vals = [lane[k] for lane in lanes]
        out[f"lane_{k}_max"] = max(vals)
        out[f"lane_{k}_min"] = min(vals)
        out[f"lane_{k}_sum"] = sum(vals)
        out[f"lane_{k}_mean"] = sum(vals) / len(vals)
    out["n_lanes"] = len(lanes)
    out.update(_stage_throughput(lanes))
    return out


def _stage_throughput(lanes: List[dict]) -> dict:
    """Per-stage throughput aggregated over all lanes, in patch/s: ``tput_<stage>_pps``.

    Each lane processes ``patches`` patches with ``<stage>_ms`` of busy time in that stage, so its
    stage rate is patches / (ms / 1e3); lanes run concurrently, so the aggregate is the sum of lane rates.
    Stages never run (0 ms on every lane, e.g. h_a/h_s on a factorized prior) give NaN.
    """
    out = {}
    for key in sorted(k for k in lanes[0] if k.endswith("_ms")):
        rates = [lane["patches"] / (lane[key] / 1e3) for lane in lanes if lane[key] > 0 and lane["patches"] > 0]
        out[f"tput_{key[:-3]}_pps"] = sum(rates) if rates else float("nan")
    return out


def collect(main_dir: Path) -> pd.DataFrame:
    """Build one row per saved run folder from ``run_meta.json`` + ``run_scores.json`` (everything in them)."""
    rows = []
    for run_dir in sorted(p for p in main_dir.iterdir() if p.is_dir()):
        meta_f, scores_f = run_dir / "run_meta.json", run_dir / f"{RUN_LABEL}_scores.json"
        for f in (meta_f, scores_f):
            if not f.exists():
                raise FileNotFoundError(f"{f} missing: run folder {run_dir.name} is incomplete")
        meta, sc = json.loads(meta_f.read_text()), json.loads(scores_f.read_text())
        rep = sc["encode_report"]
        row = dict(meta)
        # scores + run info (psnr, ssim, ..., seam/interior, label, enc_flags)
        row.update({k: v for k, v in sc.items() if k != "encode_report"})
        # scalar encode-report fields (bpp, file_bytes, payload_bytes, n_patches, grid_a, grid_r, datetime)
        row.update({k: v for k, v in rep.items() if not isinstance(v, (dict, list))})
        row.update({f"t_{k}_ms": v for k, v in rep["timing_ms"].items()})
        row.update({f"stage_{k}": v for k, v in rep["stages_ms"].items()})  # None -> NaN when not profiled
        row.update(_lane_columns(rep["lanes"]))
        pw = rep["power"]
        row.update(avg_power_w=pw["avg_power_w"], energy_j=pw["energy_j"], power_ok=pw["ok"])
        row.update({f"power_{k}_w": v for k, v in pw["groups_w"].items()})
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no run folders under {main_dir}")
    return pd.DataFrame(rows).sort_values(["model", "norm", "threads"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="caps-fpga", help="ssh host alias")
    ap.add_argument("--aggregate-only", type=Path, help="skip the sweep; rebuild sweep.csv for this main dir")
    ap.add_argument("--no-power-profile", action="store_true", help="disable power profiling for more accurate timing results")
    a = ap.parse_args()

    if a.aggregate_only:
        main_dir = a.aggregate_only
        if not main_dir.is_dir():
            sys.exit(f"{main_dir} is not a directory")
    else:
        main_dir = RESULTS_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
        main_dir.mkdir(parents=True)
        run_sweep(main_dir, a.host, power=not a.no_power_profile)

    df = collect(main_dir)
    df.to_csv(main_dir / "sweep.csv", index=False)
    print(f"\n[sweep] {len(df)} runs -> {main_dir / 'sweep.csv'}")
    tput_cols = sorted(c for c in df.columns if c.startswith("tput_"))
    print(df[["model", "threads", "norm", "psnr", "ssim", "bpp", "t_total_ms", "avg_power_w", "energy_j"] + tput_cols].to_string())


if __name__ == "__main__":
    main()
