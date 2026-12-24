"""python sweep_stream_remote.py

sweep stream_pipeline over model x threads x normalization x entropy coder on the board.

Each combination runs ``run_stream_remote`` into its own run folder under one main results folder:

``--encode-only`` measures encode performance only: no decode, no scoring, so sweep.csv has no quality
columns (psnr, ssim, ...). Timing, power and bpp come from the encode report either way. Each run folder still
gets its .ddc, so it can be decoded and scored later.

Every run's .ddc is hashed (``run.ddc.sha256``, column ``ddc_sha256``). All runs of one model must produce the
same bitstream whatever the threads, norm and entropy coder; if they do not, the sweep lists the differing runs
and exits non-zero after writing sweep.csv.

Re-aggregate an existing sweep without touching the board: ``--aggregate-only <main_dir>``.

On the board, every run writes its .ddc / recon / encode JSON to BOARD_OUT on /tmp (a RAM tmpfs), so the
SD card's write speed does not enter t_write / t_total. Each run overwrites the previous one (same
RUN_LABEL); each run first deletes the previous run's files to free that RAM, and the folder is removed
when the sweep ends. Before every encode the
input tile is read to /dev/null (warm_tile), so it comes from the page cache and SD read speed is not timed.
"""

import argparse
import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import List, Optional

import pandas as pd
import rootutils

root = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.fpga.run_stream_remote import run_stream_remote, ssh  # noqa: E402

# models = ["ResFP-relu_s0_L1000_pt_opt", "FP-relu_s0_L1000_pt_opt"]
models = ["FP-relu_s0_L1000_pt_noargmax"]
thread_count = [1, 2, 3, 4, 6, 8, 9, 10, 11, 12]
norm_method = ["linear", "neon", "hw-norm"]  # stream_pipeline flags: no flag / --neon / --hw-norm
entropy_method = ["cpu", "hw-entropy"]  # stream_pipeline flags: no flag / --hw-entropy (FP/ResFP only)

BASE_FLAGS = "--p0 --fanout --windowed --prefetch --entropy --overlap 2"
RUN_LABEL = "run"  # file prefix inside every run folder
RESULTS_ROOT = root / "results/stream_sweep"
BOARD_TILE = "data/full_scene_i16.npy"  # board-relative full-scene input (host scoring reference is the same file)
BOARD_OUT = "/tmp/stream_sweep"  # board-side output dir: tmpfs (RAM), so SD write speed is not timed


def build_flags(thread_cnt: int, norm: str, entropy: str, power: bool) -> str:
    return (BASE_FLAGS + f" --threads {thread_cnt}" +
            (f" --{norm}" if not norm == "linear" else "") +
            (f" --{entropy}" if not entropy == "cpu" else "") +
            (" --power" if power else ""))


def run_name(model: str, threads: int, norm: str, entropy: str) -> str:
    return f"{model}_t{threads}_{norm}_{entropy}"

def model_path(model_name: str) -> str:
    return f"models/{model_name}"


def run_sweep(main_dir: Path, host: str, power: bool, ssh_config: Optional[str], encode_only: bool) -> None:
    """Run every (model, threads, norm, entropy) combination; one run folder each under ``main_dir``."""
    combos = list(product(models, thread_count, norm_method, entropy_method))

    pending: List[Future] = []
    try:
        _run_combos(combos, main_dir, host, power, pending, ssh_config, encode_only)
    finally:
        # Free the board RAM held by the last run's files (the tmpfs is not cleared until reboot)
        ssh(host, f"rm -rf {BOARD_OUT}", ssh_config)


def _run_combos(combos, main_dir: Path, host: str, power: bool, pending: List[Future],
                ssh_config: Optional[str], encode_only: bool) -> None:
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, (model, threads, norm, entropy) in enumerate(combos, 1):
            name = run_name(model, threads, norm, entropy)
            run_dir = main_dir / name
            run_dir.mkdir(parents=True, exist_ok=False)
            print(f"\n===== [{i}/{len(combos)}] {name} =====", flush=True)
            (run_dir / "run_meta.json").write_text(
                json.dumps({"model": model, "threads": threads, "norm": norm, "entropy": entropy,
                            "power_profile": power, "encode_only": encode_only,
                            "enc_flags": build_flags(threads, norm, entropy, power)}, indent=2)
            )
            fut = run_stream_remote(
                RUN_LABEL, enc_flags=build_flags(threads, norm, entropy, power), host=host, model=model_path(model),
                board_out=BOARD_OUT, board_tile=BOARD_TILE, warm_tile=True, out_dir=run_dir, executor=pool, ssh_config=ssh_config,
                encode_only=encode_only,
            )
            # run_stream_remote returns Union[dict, Future[dict]]; with an executor it is always a Future.
            if not isinstance(fut, Future):
                raise TypeError(f"run_stream_remote with an executor returned {type(fut).__name__}, expected Future")
            pending.append(fut)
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
    """Build one row per saved run folder from ``run_meta.json`` + ``run_scores.json`` (everything in them),
    or ``run_encode.json`` for an encode-only run."""
    rows = []
    for run_dir in sorted(p for p in main_dir.iterdir() if p.is_dir()):
        meta_f = run_dir / "run_meta.json"
        if not meta_f.exists():
            raise FileNotFoundError(f"{meta_f} missing: run folder {run_dir.name} is incomplete")
        meta = json.loads(meta_f.read_text())
        # sweeps from before --encode-only have no such key: they were all scored
        encode_only = meta.get("encode_only", False)
        result_f = run_dir / f"{RUN_LABEL}_{'encode' if encode_only else 'scores'}.json"
        if not result_f.exists():
            raise FileNotFoundError(f"{result_f} missing: run folder {run_dir.name} is incomplete")
        result = json.loads(result_f.read_text())
        sc = {} if encode_only else result
        rep = result if encode_only else result["encode_report"]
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
        sha_f = run_dir / f"{RUN_LABEL}.ddc.sha256"  # absent in sweeps from before hashing
        row["ddc_sha256"] = sha_f.read_text().split()[0] if sha_f.exists() else None
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no run folders under {main_dir}")
    return pd.DataFrame(rows).sort_values(["model", "norm", "entropy", "threads"]).reset_index(drop=True)


def check_hashes(df: pd.DataFrame) -> bool:
    """Compare the .ddc sha256 across all runs of each model; print the result, False on any mismatch.
    Runs without a hash are reported as not checked."""
    ok = True
    for model, runs in df.groupby("model"):
        unhashed = int(runs["ddc_sha256"].isna().sum())
        if unhashed:
            print(f"[sha256] {model}: {unhashed}/{len(runs)} runs have no hash, NOT checked")
        groups = runs.dropna(subset=["ddc_sha256"]).groupby("ddc_sha256")
        if groups.ngroups == 1:
            sha, same = next(iter(groups))
            print(f"[sha256] {model}: {len(same)} runs identical ({sha})")
        elif groups.ngroups > 1:
            ok = False
            print(f"[sha256] {model}: MISMATCH, {groups.ngroups} different .ddc files")
            for sha, same in sorted(groups, key=lambda g: -len(g[1])):
                names = [run_name(model, r.threads, r.norm, r.entropy) for r in same.itertuples()]
                print(f"  {sha} ({len(same)} runs): {', '.join(names)}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="caps-fpga", help="ssh host alias")
    ap.add_argument("--aggregate-only", type=Path, help="skip the sweep; rebuild sweep.csv for this main dir")
    ap.add_argument("--no-power-profile", action="store_true", help="disable power profiling for more accurate timing results")
    ap.add_argument("--encode-only", action="store_true", help="performance only: skip decode and quality scoring (the .ddc is still copied back)")
    ap.add_argument("--ssh-config", default=None, help="ssh config file for this sweep, passed to ssh and scp as -F (default: your own ~/.ssh/config)")
    a = ap.parse_args()

    if a.aggregate_only:
        main_dir = a.aggregate_only
        if not main_dir.is_dir():
            sys.exit(f"{main_dir} is not a directory")
    else:
        main_dir = RESULTS_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
        main_dir.mkdir(parents=True)
        run_sweep(main_dir, a.host, power=not a.no_power_profile, ssh_config=a.ssh_config, encode_only=a.encode_only)

    df = collect(main_dir)
    df.to_csv(main_dir / "sweep.csv", index=False)
    print(f"\n[sweep] {len(df)} runs -> {main_dir / 'sweep.csv'}")
    tput_cols = sorted(c for c in df.columns if c.startswith("tput_"))
    quality_cols = [c for c in ("psnr", "ssim") if c in df.columns]  # absent in an encode-only sweep
    print(df[["model", "threads", "norm", "entropy", *quality_cols, "bpp", "t_total_ms", "avg_power_w", "energy_j"] + tput_cols].to_string())
    if not check_hashes(df):
        sys.exit(1)


if __name__ == "__main__":
    main()
