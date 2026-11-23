"""Visualise a stream-pipeline thread sweep (``sweep.csv`` from sweep_stream_remote.py).

Produces, next to the CSV (or in --out-dir):
  sweep_throughput.{png,pdf}  end-to-end throughput (n_patches / t_total) vs threads,
                              one line per (model, norm backend)
  sweep_time.{png,pdf}        total wall time + speedup vs threads, and per-stage
                              busiest-lane time (one panel per stage, shared y axis)
  sweep_psnr_gap[_<model>]    one figure per model: PSNR gap (dB) of every backend vs the reference backend (bars).
                              Skipped for a model when every gap is below PSNR_GAP_MIN_DB (all backends match).
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STAGES = ["normalize", "ga", "ha", "entropy", "hs"]
STAGE_LABEL = {
    "normalize": "LogNorm",
    "ga": "g_a (DPU)",
    "ha": "h_a (DPU)",
    "hs": "h_s (DPU)",
    "entropy": "Entropy (CPU)",
}
#   #1f77b4 blue    -> hw-norm  (LogNorm on the FPGA fabric)
#   #d62728 red     -> linear   (plain linear normalisation)
#   #2ca02c green   -> neon     (NEON SIMD on the CPU)
#   #9467bd purple  -> unused by the current sweep; reserved for a 4th backend
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    required = {"model", "threads", "norm", "psnr", "t_total_ms", "n_patches"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv}: missing required columns {sorted(missing)}")
    dup = df.duplicated(["model", "norm", "threads"], keep=False)
    if dup.any():
        raise ValueError(f"{csv}: duplicate (model, norm, threads) rows:\n{df[dup][['model','norm','threads']]}")
    return df.sort_values(["model", "norm", "threads"])


def active_stages(df: pd.DataFrame, prefix: str, suffix: str) -> list:
    """Stages that have data. All-NaN ones (e.g. h_a/h_s on a factorized prior) are dropped."""
    out = []
    for s in STAGES:
        col = f"{prefix}{s}{suffix}"
        if col not in df.columns:
            raise ValueError(f"column {col} missing from CSV")
        if df[col].notna().any():
            out.append(s)
        else:
            print(f"[plot] {col}: no data (stage absent in this model) -> panel skipped")
    return out


def color_map(norms) -> dict:
    return {n: COLORS[i % len(COLORS)] for i, n in enumerate(norms)}


LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def style_map(models) -> dict:
    """Colour encodes the norm backend; linestyle + marker encode the model."""
    return {m: {"ls": LINESTYLES[i % len(LINESTYLES)], "marker": MARKERS[i % len(MARKERS)]}
            for i, m in enumerate(models)}


def series(df, cmap, smap):
    """Yield (group, plot kwargs) for every (model, norm) line. Labels carry the model only if >1."""
    multi = len(smap) > 1
    for (model, norm), g in df.groupby(["model", "norm"]):
        label = f"{model} / {norm}" if multi else norm
        yield g, dict(color=cmap[norm], ls=smap[model]["ls"], marker=smap[model]["marker"], label=label)


def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("png", "svg"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[plot] wrote {p}")
    plt.close(fig)


def stage_panels(df, stages, col_fn, ylabel, title, cmap, smap, ticks):
    fig, axes = plt.subplots(1, len(stages), figsize=(3.4 * len(stages), 3.6), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], stages):
        col = col_fn(s)
        for g, kw in series(df, cmap, smap):
            ax.plot(g["threads"], g[col], **kw)
        ax.set_title(STAGE_LABEL[s])
        ax.set_xlabel("threads")
        ax.set_xticks(ticks)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    axes[0][0].legend(title="model / norm" if len(smap) > 1 else "norm backend", fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_throughput(df, out_dir, cmap, smap, ticks):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for g, kw in series(df, cmap, smap):
        ax.plot(g["threads"], g["n_patches"] / (g["t_total_ms"] / 1e3), **kw)
    ax.set_xlabel("threads")
    ax.set_ylabel("end-to-end throughput [patches/s]")
    ax.set_xticks(ticks)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(title="model / norm" if len(smap) > 1 else "norm backend", fontsize=7)
    ax.set_title("Total throughput (n_patches / t_total)")
    fig.tight_layout()
    save(fig, out_dir, "sweep_throughput")


def plot_time(df, out_dir, cmap, smap, ticks):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    for g, kw in series(df, cmap, smap):
        a1.plot(g["threads"], g["t_total_ms"] / 1e3, **kw)
        base = g.loc[g["threads"].idxmin()]
        a2.plot(g["threads"], base["t_total_ms"] / g["t_total_ms"], **kw)
    tmax = df["threads"].max()
    a2.plot([1, tmax], [1, tmax], "k:", lw=1, label="ideal")
    a1.set_ylabel("total wall time [s]")
    a1.set_ylim(bottom=0)
    a2.set_ylabel("speedup vs 1 thread")
    for ax in (a1, a2):
        ax.set_xlabel("threads")
        ax.set_xticks(ticks)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Total processing time vs threads")
    fig.tight_layout()
    save(fig, out_dir, "sweep_time")

    # Per-stage time of the busiest lane (the critical path), same y scale
    stages = active_stages(df, "lane_", "_ms_max")
    fig = stage_panels(df, stages, lambda s: f"lane_{s}_ms_max", "busiest-lane time [ms]",
                       "Per-stage time on the busiest lane (same y scale)", cmap, smap, ticks)
    save(fig, out_dir, "sweep_time_stages")


# PSNR-gap figures are skipped when every backend is within this many dB of the reference
# (an all-zero bar chart carries no information; state the number in the text instead).
PSNR_GAP_MIN_DB = 0.005


def plot_psnr_gap(df, out_dir, cmap, ticks, reference):
    """One figure per model (the reference backend is compared within a model)."""
    models = list(df["model"].unique())
    for m in models:
        suffix = f"_{m}" if len(models) > 1 else ""
        _plot_psnr_gap_one(df[df["model"] == m], out_dir, cmap, ticks, reference, m, suffix)


def _plot_psnr_gap_one(df, out_dir, cmap, ticks, reference, model, suffix):
    norms = list(df["norm"].unique())
    if reference not in norms:
        raise ValueError(f"reference norm '{reference}' not in CSV for model {model} (have {norms})")
    others = [n for n in norms if n != reference]
    ref = df[df["norm"] == reference].set_index("threads")["psnr"]

    # Per backend: (thread counts, PSNR gap in dB) against the reference
    gaps = {}
    for n in others:
        g = df[df["norm"] == n].set_index("threads")["psnr"]
        common = ref.index.intersection(g.index)
        if len(common) == 0:
            raise ValueError(f"norm '{n}' and reference '{reference}' share no thread counts (model {model})")
        gaps[n] = (common, (g[common] - ref[common]).values)

    max_gap = max(abs(gap).max() for _, gap in gaps.values())
    if max_gap < PSNR_GAP_MIN_DB:
        print(f"[plot] sweep_psnr_gap{suffix}: max |gap| {max_gap:.2e} dB < {PSNR_GAP_MIN_DB} dB "
              f"-> figure skipped (all backends match {reference})")
        return

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    width = 0.7 / len(others)
    lo = 0.0
    for k, n in enumerate(others):
        common, gap = gaps[n]
        lo = min(lo, gap.min())
        xs = [ticks.index(t) + (k - (len(others) - 1) / 2) * width for t in common]
        bars = ax.bar(xs, gap, width=width, color=cmap[n], label=n)
        ax.bar_label(bars, labels=["0.00 dB" if abs(v) < 0.005 else f"{v:+.2f}" for v in gap],
                     fontsize=7, padding=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(min(-0.5, lo * 1.3), 0.3)
    ax.set_ylabel(f"PSNR gap vs {reference} [dB]")
    ax.set_xlabel("threads")
    ax.set_xticks(range(len(ticks)), ticks)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Quality cost of each norm backend (reference: {reference})\n{model}")
    fig.tight_layout()
    save(fig, out_dir, f"sweep_psnr_gap{suffix}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out-dir", type=Path, help="default: directory of the CSV")
    ap.add_argument("--reference", default="neon", help="norm backend used as the PSNR reference (default: neon)")
    args = ap.parse_args()

    out_dir = args.out_dir or args.csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load(args.csv)
    cmap = color_map(df["norm"].unique())
    smap = style_map(df["model"].unique())
    ticks = sorted(df["threads"].unique())
    plot_throughput(df, out_dir, cmap, smap, ticks)
    plot_time(df, out_dir, cmap, smap, ticks)
    plot_psnr_gap(df, out_dir, cmap, ticks, args.reference)


if __name__ == "__main__":
    main()
