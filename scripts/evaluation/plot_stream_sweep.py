"""Visualise a stream-pipeline thread sweep (``sweep.csv`` from sweep_stream_remote.py).

Each run is one (model, threads, norm backend, entropy coder). Line plots encode the norm backend
as colour, the entropy coder as marker (circle cpu, square hw-entropy) and the model as linestyle.

Produces, next to the CSV (or in --out-dir), each as .png + .svg:
  sweep_throughput            end-to-end throughput (n_patches / t_total) vs threads,
                              one line per (model, norm, entropy)
  sweep_time                  total wall time + speedup vs threads
  sweep_time_stages           per-stage busiest-lane time (one panel per stage, shared y axis)
  sweep_stage_tput_<stage>    one separate figure per stage: aggregate stage throughput (tput_<stage>_pps,
                              sum over lanes of patches / stage busy time) vs threads, one line per
                              (model, norm, entropy), own y scale. Stages absent from every run are skipped.
  sweep_time_breakdown[_<m>]  one figure per model: stacked bar of total wall time per run, split into
                              the stages of the critical lane (the lane with the largest summed stage
                              time), the final .ddc write, and "other" = t_total minus both (setup,
                              patch fill, read waits, lane tail imbalance), so each bar sums to t_total
  sweep_entropy[_<model>]     one figure per model: cpu vs hw-entropy — end-to-end throughput,
                              entropy-stage wall time per patch and (if power was measured on every
                              run) energy per patch. One thread count: grouped bars per norm, hw-entropy
                              bars labelled with the gain vs cpu. Several: lines vs threads, values on
                              top, hw-entropy / cpu gain below. Skipped with a single entropy coder.
  sweep_psnr_gap[_<model>]    one figure per model: PSNR gap (dB) of every norm backend vs the
                              reference norm backend, per entropy coder (bars). Skipped for a model
                              when every gap is below PSNR_GAP_MIN_DB (all backends match).
  sweep_speedup[_<model>]     one figure per model: heatmap of end-to-end throughput of every
                              (norm, entropy) relative to the (--reference norm, cpu entropy) run at the
                              same thread count. Skipped when the sweep has no cpu-entropy runs.
  sweep_bottleneck[_<model>]  one figure per model, panels at the lowest and highest thread count:
                              end-to-end throughput (bar, log y) per (norm, entropy) with every stage's
                              throughput (tput_<stage>_pps) as a hollow marker, shape = stage; the lowest one
                              (filled, labelled) is the binding stage.

The script also prints the PSNR / bpp difference between hw-entropy and cpu for each run pair. The
entropy coder is lossless, so both should be zero.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

STAGES = ["normalize", "ga", "ha", "entropy", "hs"]
STAGE_LABEL = {
    "normalize": "LogNorm",
    "ga": "g_a (DPU)",
    "ha": "h_a (DPU)",
    "hs": "h_s (DPU)",
    "entropy": "Entropy",  # CPU or FPGA, depending on the run's entropy coder
}
#   #1f77b4 blue    -> hw-norm  (LogNorm on the FPGA fabric)
#   #d62728 red     -> linear   (plain linear normalisation)
#   #2ca02c green   -> neon     (NEON SIMD on the CPU)
#   #9467bd purple  -> unused by the current sweep; reserved for a 4th backend
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
# Entropy coder -> marker (lines) / hatch (bars); the CPU coder is the baseline.
ENTROPY_REF = "cpu"
ENTROPY_MARKER = {"cpu": "o", "hw-entropy": "s"}
ENTROPY_HATCH = {"cpu": "", "hw-entropy": "//"}
KEYS = ["model", "norm", "entropy", "threads"]


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv).copy()  # de-fragment the ~150-column frame before adding columns
    required = {"model", "threads", "norm", "psnr", "bpp", "t_total_ms", "n_patches", "enc_flags"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv}: missing required columns {sorted(missing)}")
    if "entropy" not in df.columns:
        # Sweeps from before the entropy axis existed: recover the coder from the actual run flags.
        df["entropy"] = ["hw-entropy" if "--hw-entropy" in f.split() else "cpu" for f in df["enc_flags"]]
        print(f"[plot] {csv}: no 'entropy' column (pre-entropy-axis sweep) -> derived from enc_flags: "
              f"{sorted(df['entropy'].unique())}")
    unknown = set(df["entropy"]) - set(ENTROPY_MARKER)
    if unknown:
        raise ValueError(f"{csv}: unknown entropy coder(s) {sorted(unknown)} (known: {sorted(ENTROPY_MARKER)})")
    dup = df.duplicated(KEYS, keep=False)
    if dup.any():
        raise ValueError(f"{csv}: duplicate (model, norm, entropy, threads) rows:\n{df[dup][KEYS]}")
    return df.sort_values(KEYS)


def active_stages(df: pd.DataFrame, prefix: str, suffix: str) -> list:
    """Stages that have data. All-NaN / all-zero ones are dropped: stream_pipeline logs 0 ms for a stage
    the model lacks (h_a/h_s on a factorized prior), so a stage is kept if any run in the CSV has it."""
    out = []
    for s in STAGES:
        col = f"{prefix}{s}{suffix}"
        if col not in df.columns:
            raise ValueError(f"column {col} missing from CSV")
        if (df[col].fillna(0) != 0).any():
            out.append(s)
        else:
            print(f"[plot] {col}: no data on any run (stage absent in this model) -> panel skipped")
    return out


def color_map(norms) -> dict:
    return {n: COLORS[i % len(COLORS)] for i, n in enumerate(norms)}


LINESTYLES = ["-", "--", ":", "-."]


def style_map(models) -> dict:
    """Colour encodes the norm backend, marker the entropy coder, linestyle the model."""
    return {m: {"ls": LINESTYLES[i % len(LINESTYLES)]} for i, m in enumerate(models)}


def legend_title(df) -> str:
    parts = [name for name, col in (("model", "model"), ("norm", "norm"), ("entropy", "entropy"))
             if col == "norm" or df[col].nunique() > 1]
    return " / ".join(parts)


def series(df, cmap, smap):
    """Yield (group, plot kwargs) for every (model, norm, entropy) line.
    Labels carry the model / entropy coder only when the sweep varies them."""
    multi_model = df["model"].nunique() > 1
    multi_ent = df["entropy"].nunique() > 1
    for (model, norm, ent), g in df.groupby(["model", "norm", "entropy"]):
        label = " / ".join(([model] if multi_model else []) + [norm] + ([ent] if multi_ent else []))
        yield g, dict(color=cmap[norm], ls=smap[model]["ls"], marker=ENTROPY_MARKER[ent], label=label)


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
    axes[0][0].legend(title=legend_title(df), fontsize=7)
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
    ax.legend(title=legend_title(df), fontsize=7)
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


def plot_stage_throughput(df, out_dir, cmap, smap, ticks):
    """One separate figure per stage: aggregate stage throughput (tput_<stage>_pps, the sum over lanes of
    lane patches / lane stage busy time) vs threads, one line per (model, norm, entropy). Each figure has
    its own y scale, so the stages are not squashed onto the slowest one's range."""
    for s in active_stages(df, "tput_", "_pps"):
        col = f"tput_{s}_pps"
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for g, kw in series(df, cmap, smap):
            ax.plot(g["threads"], g[col], **kw)
        ax.set_xlabel("threads")
        ax.set_ylabel("stage throughput [patches/s]")
        ax.set_xticks(ticks)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(title=legend_title(df), fontsize=7)
        ax.set_title(f"{STAGE_LABEL[s]} throughput (summed over lanes)")
        fig.tight_layout()
        save(fig, out_dir, f"sweep_stage_tput_{s}")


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
    entropies = list(df["entropy"].unique())

    # Per (norm, entropy): (thread counts, PSNR gap in dB) against the reference norm, same entropy coder
    gaps = {}
    for ent in entropies:
        de = df[df["entropy"] == ent]
        ref = de[de["norm"] == reference].set_index("threads")["psnr"]
        if ref.empty:
            raise ValueError(f"reference norm '{reference}' has no '{ent}' runs (model {model})")
        for n in others:
            g = de[de["norm"] == n].set_index("threads")["psnr"]
            common = ref.index.intersection(g.index)
            if len(common) == 0:
                raise ValueError(f"norm '{n}' and reference '{reference}' share no thread counts "
                                 f"(model {model}, entropy {ent})")
            gaps[(n, ent)] = (common, (g[common] - ref[common]).values)

    max_gap = max(abs(gap).max() for _, gap in gaps.values())
    if max_gap < PSNR_GAP_MIN_DB:
        print(f"[plot] sweep_psnr_gap{suffix}: max |gap| {max_gap:.2e} dB < {PSNR_GAP_MIN_DB} dB "
              f"-> figure skipped (all backends match {reference})")
        return

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    width = 0.7 / len(gaps)
    lo = 0.0
    for k, ((n, ent), (common, gap)) in enumerate(gaps.items()):
        lo = min(lo, gap.min())
        xs = [ticks.index(t) + (k - (len(gaps) - 1) / 2) * width for t in common]
        label = f"{n} / {ent}" if len(entropies) > 1 else n
        bars = ax.bar(xs, gap, width=width, color=cmap[n], hatch=ENTROPY_HATCH[ent], edgecolor="white",
                      label=label)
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


def entropy_pairs(df) -> pd.DataFrame:
    """Join every hw-entropy run to its cpu twin (same model, norm, threads); columns get _cpu / _hw."""
    keys = ["model", "norm", "threads"]
    cpu = df[df["entropy"] == ENTROPY_REF].set_index(keys)
    hw = df[df["entropy"] != ENTROPY_REF].set_index(keys)
    orphans = hw.index.difference(cpu.index)
    if len(orphans):
        raise ValueError(f"hw-entropy runs without a cpu twin (model, norm, threads): {list(orphans)}")
    return cpu.join(hw, how="inner", lsuffix="_cpu", rsuffix="_hw").copy().reset_index()


# Stacked-bar segment colours (the norm-backend palette is reserved for the line plots)
SEGMENT_COLOR = {
    "normalize": "#8c564b", "ga": "#1f77b4", "ha": "#17becf", "entropy": "#ff7f0e", "hs": "#bcbd22",
    "write": "#7f7f7f", "other": "#d9d9d9",
}
SEGMENT_LABEL = {**STAGE_LABEL, "write": ".ddc write", "other": "other (setup, fill, read wait, idle)"}


def critical_lane_breakdown(df) -> pd.DataFrame:
    """Per run, split t_total into: critical-lane stage times + write + other (the remainder).

    Lanes run their patches through the stages serially and in parallel with each other, the prefetch
    read overlaps them, and the .ddc write follows the lane join. The critical lane is the one with
    the largest summed stage time."""
    rows = []
    for _, r in df.iterrows():
        n_lanes = int(r["n_lanes"])
        lanes = []
        for i in range(n_lanes):
            cols = [f"lane{i}_{st}_ms" for st in STAGES]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"n_lanes={n_lanes} but CSV lacks {missing}")
            lanes.append({st: (0.0 if pd.isna(r[f"lane{i}_{st}_ms"]) else r[f"lane{i}_{st}_ms"]) for st in STAGES})
        crit = max(lanes, key=lambda d: sum(d.values()))
        other = r["t_total_ms"] - sum(crit.values()) - r["t_write_ms"]
        if other < 0:
            raise ValueError(f"{r['model']} / {r['norm']} / {r['entropy']} / t{r['threads']}: critical lane "
                             f"({sum(crit.values()):.1f} ms) + write ({r['t_write_ms']:.1f} ms) exceeds "
                             f"t_total ({r['t_total_ms']:.1f} ms): stage timers overlap; breakdown invalid")
        # Segment columns are prefixed: the stage "entropy" would otherwise clobber the coder column
        rows.append({**{k: r[k] for k in KEYS}, **{f"seg_{st}": v for st, v in crit.items()},
                     "seg_write": r["t_write_ms"], "seg_other": other,
                     "t_total_ms": r["t_total_ms"]})
    return pd.DataFrame(rows)


def plot_time_breakdown(df, out_dir):
    """Stacked bar per run: total wall time split by stage (critical lane) + write + other."""
    if "n_lanes" not in df.columns or "t_write_ms" not in df.columns:
        raise ValueError("CSV lacks n_lanes / t_write_ms: needed for the time breakdown")
    bd = critical_lane_breakdown(df)
    models = list(bd["model"].unique())
    for m in models:
        b = bd[bd["model"] == m].sort_values(["threads", "norm", "entropy"]).reset_index(drop=True)
        segs = [st for st in STAGES if (b[f"seg_{st}"] > 0).any()]
        for st in STAGES:
            if st not in segs:
                print(f"[plot] sweep_time_breakdown ({m}): stage {st} is zero on every run -> not drawn")
        segs += ["write", "other"]

        multi_t = b["threads"].nunique() > 1
        multi_e = b["entropy"].nunique() > 1
        xlabels = ["\n".join([r["norm"]] + ([r["entropy"]] if multi_e else []) + ([f"t{r['threads']}"] if multi_t else []))
                   for _, r in b.iterrows()]
        fig, ax = plt.subplots(figsize=(max(5.0, 1.0 * len(b) + 2.5), 4.2))
        xs = range(len(b))
        bottom = pd.Series(0.0, index=b.index)
        for seg in segs:
            v = b[f"seg_{seg}"] / 1e3
            bars = ax.bar(xs, v, bottom=bottom, width=0.65, color=SEGMENT_COLOR[seg], edgecolor="white",
                          linewidth=0.6, label=SEGMENT_LABEL[seg])
            # In-bar value when the segment is tall enough to hold it (>= 6 % of the tallest bar)
            ax.bar_label(bars, labels=[f"{x:.2f}" if x >= 0.06 * b["t_total_ms"].max() / 1e3 else "" for x in v],
                         label_type="center", fontsize=6.5)
            bottom += v
        totals = b["t_total_ms"] / 1e3
        for x, t in zip(xs, totals):
            ax.text(x, t, f"{t:.2f} s", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(list(xs), xlabels, fontsize=8)
        ax.set_ylabel("wall time [s]")
        ax.set_ylim(0, totals.max() * 1.1)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.set_title(f"Total wall time split by stage (critical lane)\n{m}", fontsize=10)
        fig.tight_layout()
        save(fig, out_dir, f"sweep_time_breakdown_{m}" if len(models) > 1 else "sweep_time_breakdown")


def check_entropy_lossless(df) -> None:
    """The entropy coder is lossless: hw-entropy must match cpu in PSNR and bpp."""
    if df["entropy"].nunique() < 2:
        return
    p = entropy_pairs(df)
    d_psnr = (p["psnr_hw"] - p["psnr_cpu"]).abs().max()
    d_bpp = (p["bpp_hw"] - p["bpp_cpu"]).abs().max()
    print(f"[plot] hw-entropy vs cpu over {len(p)} run pairs: max |dPSNR| = {d_psnr:.3e} dB, "
          f"max |dbpp| = {d_bpp:.3e}")
    if d_psnr > 0 or d_bpp > 0:
        print("[plot] WARNING: hw-entropy and cpu differ: the coders are not bit-exact on this sweep")


def _bar_metric(ax, p, metric, ylabel, cmap, higher_is_better):
    """Grouped bars: one group per (norm, threads), cpu (plain) + hw-entropy (hatched) side by side.
    The hw-entropy bar is labelled with its ratio vs cpu (>1 means hw-entropy is better)."""
    multi_t = p["threads"].nunique() > 1
    xs = range(len(p))
    w = 0.38
    for off, sfx, ent in ((-w / 2, "_cpu", ENTROPY_REF), (w / 2, "_hw", "hw-entropy")):
        vals = metric(p, sfx)
        bars = ax.bar([x + off for x in xs], vals, width=w, color=[cmap[n] for n in p["norm"]],
                      hatch=ENTROPY_HATCH[ent], edgecolor="white", label=ent)
        if sfx == "_hw":
            ref = metric(p, "_cpu")
            ratio = vals / ref if higher_is_better else ref / vals
            ax.bar_label(bars, labels=[f"{r:.2f}×" for r in ratio], fontsize=7, padding=2)
    ax.set_xticks(list(xs), [f"{n}\nt{t}" if multi_t else n for n, t in zip(p["norm"], p["threads"])])
    ax.set_ylabel(ylabel)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)  # head-room for the ratio labels
    ax.grid(alpha=0.3, axis="y")


def entropy_ms_per_patch(df) -> pd.Series:
    """Entropy-stage wall time per patch, in ms: sum over lanes of lane<i>_entropy_ms / n_patches. Includes
    waiting (CPU time-slicing with more threads than A53 cores; the shared hw-entropy kernel serialises
    run()), so it is the per-patch cost a lane sees, not the coder's isolated latency."""
    out = []
    for _, r in df.iterrows():
        cols = [f"lane{i}_entropy_ms" for i in range(int(r["n_lanes"]))]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"n_lanes={int(r['n_lanes'])} but CSV lacks {missing}")
        out.append(sum(r[c] for c in cols) / r["n_patches"])
    return pd.Series(out, index=df.index)


def plot_entropy(df, out_dir, cmap):
    """cpu vs hw-entropy, one figure per model. A single thread count gives grouped bars (one group per
    norm, hw-entropy bar labelled with its gain vs cpu); several thread counts give lines vs threads,
    values on the top row and the hw-entropy / cpu gain on the bottom row."""
    if df["entropy"].nunique() < 2:
        print(f"[plot] sweep_entropy: single entropy coder {sorted(df['entropy'].unique())} -> figure skipped")
        return
    d = df.copy()
    d["entropy_ms_pp"] = entropy_ms_per_patch(d)
    pairs = entropy_pairs(d)
    models = list(pairs["model"].unique())
    for m in models:
        p = pairs[pairs["model"] == m].sort_values(["threads", "norm"]).reset_index(drop=True)
        # (metric(frame, suffix), ylabel, title, higher_is_better)
        panels = [
            (lambda q, s: q["n_patches" + s] / (q["t_total_ms" + s] / 1e3),
             "end-to-end [patches/s]", "Throughput", True),
            (lambda q, s: q["entropy_ms_pp" + s],
             "entropy time [ms/patch]", "Entropy stage (wall time per patch)", False),
        ]
        has_power = "energy_j_cpu" in p.columns and p[["power_ok_cpu", "power_ok_hw"]].astype(bool).all().all()
        if has_power:
            panels.append((lambda q, s: q["energy_j" + s] / q["n_patches" + s] * 1e3,
                           "energy [mJ/patch]", "Energy", False))
        else:
            print(f"[plot] sweep_entropy ({m}): power not measured on every run -> energy panel skipped")

        title = f"Entropy coder: {ENTROPY_REF} vs hw-entropy\n{m}"
        if p["threads"].nunique() > 1:
            fig = _entropy_lines(p, panels, cmap, title)
        else:
            fig = _entropy_bars(p, panels, cmap, title)
        save(fig, out_dir, f"sweep_entropy_{m}" if len(models) > 1 else "sweep_entropy")


def _entropy_bars(p, panels, cmap, title):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), squeeze=False)
    for ax, (metric, ylabel, ptitle, hib) in zip(axes[0], panels):
        _bar_metric(ax, p, metric, ylabel, cmap, hib)
        ax.set_title(ptitle, fontsize=10)
    # Neutral swatches: colour is the norm backend (x axis), hatch is the entropy coder
    handles = [Patch(facecolor="0.6", edgecolor="white", hatch=ENTROPY_HATCH[e], label=e)
               for e in (ENTROPY_REF, "hw-entropy")]
    fig.legend(handles=handles, title="entropy coder (bar label: hw-entropy gain vs cpu)", fontsize=8,
               title_fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


ENTROPY_LS = {"cpu": "-", "hw-entropy": "--"}


def _entropy_lines(p, panels, cmap, title):
    """Top row: metric vs threads, colour = norm, solid cpu / dashed hw-entropy.
    Bottom row: hw-entropy gain vs cpu (>1 = hw-entropy better), one line per norm."""
    ticks = sorted(p["threads"].unique())
    norms = list(p["norm"].unique())
    fig, axes = plt.subplots(2, len(panels), figsize=(3.9 * len(panels), 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2]}, squeeze=False)
    for j, (metric, ylabel, ptitle, hib) in enumerate(panels):
        top, bot = axes[0][j], axes[1][j]
        for n in norms:
            q = p[p["norm"] == n]
            for sfx, ent in (("_cpu", ENTROPY_REF), ("_hw", "hw-entropy")):
                top.plot(q["threads"], metric(q, sfx), color=cmap[n], ls=ENTROPY_LS[ent],
                         marker=ENTROPY_MARKER[ent], ms=5)
            cpu, hw = metric(q, "_cpu"), metric(q, "_hw")
            bot.plot(q["threads"], hw / cpu if hib else cpu / hw, color=cmap[n], marker="o", ms=5)
        top.set_title(ptitle, fontsize=10)
        top.set_ylabel(ylabel)
        top.set_ylim(bottom=0)
        bot.axhline(1, color="k", lw=0.8)
        bot.set_ylabel("hw-entropy gain vs cpu [×]")
        bot.set_xlabel("threads")
        bot.set_xticks(ticks)
        for ax in (top, bot):
            ax.grid(alpha=0.3)
    handles = [Line2D([], [], color=cmap[n], lw=2, label=n) for n in norms]
    handles += [Line2D([], [], color="0.3", ls=ENTROPY_LS[e], marker=ENTROPY_MARKER[e], ms=5, label=e)
                for e in (ENTROPY_REF, "hw-entropy")]
    fig.legend(handles=handles, fontsize=8, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, -0.01),
               title="colour: norm backend   |   line: entropy coder (top row)", title_fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def combos(df) -> list:
    """(norm, entropy) pairs present in the sweep, norms in CSV order, the cpu coder before hw-entropy."""
    ents = [e for e in ENTROPY_MARKER if e in set(df["entropy"])]
    return [(n, e) for n in df["norm"].unique() for e in ents if ((df["norm"] == n) & (df["entropy"] == e)).any()]


# Diverging map for speedup: red (slower) -> neutral grey at 1.0 -> blue (faster)
SPEEDUP_CMAP = LinearSegmentedColormap.from_list("speedup", ["#b2182b", "#e0e0e0", "#2166ac"])


def plot_speedup(df, out_dir, reference):
    """One figure per model: end-to-end throughput of every (norm, entropy) relative to the
    (reference norm, cpu entropy) run at the same thread count, as an annotated heatmap."""
    if ENTROPY_REF not in set(df["entropy"]):
        print(f"[plot] sweep_speedup: no '{ENTROPY_REF}' entropy runs -> no ({reference}, {ENTROPY_REF}) "
              "baseline, figure skipped")
        return
    models = list(df["model"].unique())
    for m in models:
        d = df[df["model"] == m].copy()
        d["pps"] = d["n_patches"] / (d["t_total_ms"] / 1e3)
        tput = d.pivot(index=["norm", "entropy"], columns="threads", values="pps")
        if (reference, ENTROPY_REF) not in tput.index:
            raise ValueError(f"baseline ({reference}, {ENTROPY_REF}) missing for model {m}")
        base = tput.loc[(reference, ENTROPY_REF)]
        if base.isna().any():
            raise ValueError(f"baseline ({reference}, {ENTROPY_REF}) lacks thread counts "
                             f"{list(base[base.isna()].index)} (model {m})")
        rows = combos(d)
        ratio = tput.loc[rows].div(base, axis=1)
        threads = list(ratio.columns)

        span = max(abs(ratio.max().max() - 1), abs(1 - ratio.min().min()), 0.05)
        fig, ax = plt.subplots(figsize=(1.0 * len(threads) + 2.6, 0.5 * len(rows) + 1.4))
        im = ax.imshow(ratio.values, cmap=SPEEDUP_CMAP, vmin=1 - span, vmax=1 + span, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(threads)):
                v = ratio.values[i, j]
                if pd.isna(v):
                    continue
                dark = abs(v - 1) > 0.6 * span  # white text on the saturated ends
                ax.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=8,
                        color="white" if dark else "black",
                        fontweight="bold" if (rows[i] == (reference, ENTROPY_REF)) else "normal")
        ax.set_xticks(range(len(threads)), threads)
        ax.set_yticks(range(len(rows)), [f"{n} / {e}" for n, e in rows])
        ax.set_xlabel("threads")
        ax.set_ylabel("norm / entropy")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        cb.set_label(f"throughput vs {reference} / {ENTROPY_REF}")
        ax.set_title(f"End-to-end speedup vs {reference} / {ENTROPY_REF} (same threads)\n{m}", fontsize=10)
        fig.tight_layout()
        save(fig, out_dir, f"sweep_speedup_{m}" if len(models) > 1 else "sweep_speedup")


STAGE_MARKER = {"normalize": "v", "ga": "D", "ha": "p", "entropy": "s", "hs": "h"}


def plot_bottleneck(df, out_dir, cmap):
    """One figure per model, one panel per thread count shown (lowest and highest): a bar of end-to-end
    throughput per (norm, entropy) and, above it, each stage's throughput (tput_<stage>_pps, summed over
    lanes). The lowest stage marker is the ceiling; its gap to the bar is lane serialisation + overhead."""
    stages = active_stages(df, "tput_", "_pps")
    models = list(df["model"].unique())
    for m in models:
        d = df[df["model"] == m].copy()
        d["pps"] = d["n_patches"] / (d["t_total_ms"] / 1e3)
        rows = combos(d)
        tsel = sorted({d["threads"].min(), d["threads"].max()})
        fig, axes = plt.subplots(1, len(tsel), figsize=(max(4.5, 0.85 * len(rows) + 1.8) * len(tsel), 4.2),
                                 sharey=True, squeeze=False)
        for ax, t in zip(axes[0], tsel):
            dt = d[d["threads"] == t].set_index(["norm", "entropy"])
            xs = range(len(rows))
            for x, key in zip(xs, rows):
                if key not in dt.index:
                    raise ValueError(f"run ({m}, {key[0]}, {key[1]}, t{t}) missing from the sweep")
                r = dt.loc[key]
                ax.bar(x, r["pps"], width=0.6, color=cmap[key[0]], edgecolor="white")
                ax.text(x, r["pps"] * 0.9, f"{r['pps']:.0f}", ha="center", va="top", fontsize=7.5,
                        color="white", fontweight="bold")
                ceil = {s: r[f"tput_{s}_pps"] for s in stages if r[f"tput_{s}_pps"] > 0}
                lim = min(ceil, key=ceil.get)
                for s, v in ceil.items():
                    # Stage identity by shape (neutral ink, not to clash with the norm colours of the bars);
                    # the binding stage is filled, the others hollow
                    ax.plot(x, v, marker=STAGE_MARKER[s], ms=8, ls="none", markeredgecolor="black",
                            markerfacecolor="black" if s == lim else "white", markeredgewidth=1.0)
                ax.text(x + 0.12, ceil[lim], f"{ceil[lim]:.0f}", ha="left", va="center", fontsize=7)
            ax.set_yscale("log")
            ax.set_xticks(list(xs), [f"{n}\n{e}" for n, e in rows], fontsize=8)
            ax.set_title(f"{t} thread{'s' if t > 1 else ''}")
            ax.grid(alpha=0.3, axis="y", which="both")
            ax.set_axisbelow(True)
        axes[0][0].set_ylabel("throughput [patches/s] (log)")
        axes[0][0].set_ylim(bottom=0.4 * d[d["threads"].isin(tsel)]["pps"].min())  # room for the in-bar labels
        handles = [Line2D([], [], marker=STAGE_MARKER[s], ls="none", ms=8, markerfacecolor="white",
                          markeredgecolor="black", label=f"{STAGE_LABEL[s]} stage") for s in stages]
        handles += [Line2D([], [], marker="o", ls="none", ms=8, markerfacecolor="black", markeredgecolor="black",
                           label="filled: binding stage (lowest)"),
                    Patch(facecolor="0.6", edgecolor="white", label="end-to-end (colour: norm)")]
        fig.legend(handles=handles, fontsize=8, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"End-to-end throughput vs per-stage throughput (summed over lanes)\n{m}", fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        save(fig, out_dir, f"sweep_bottleneck_{m}" if len(models) > 1 else "sweep_bottleneck")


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
    plot_stage_throughput(df, out_dir, cmap, smap, ticks)
    plot_time_breakdown(df, out_dir)
    check_entropy_lossless(df)
    plot_entropy(df, out_dir, cmap)
    plot_psnr_gap(df, out_dir, cmap, ticks, args.reference)
    plot_speedup(df, out_dir, args.reference)
    plot_bottleneck(df, out_dir, cmap)


if __name__ == "__main__":
    main()
