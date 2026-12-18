"""The README's figures and table, from the evaluation files in results/ (written by xsoma/evaluate.py).

    python tools/make_figures.py [--results results] [--figures figures]   # figures (light and dark), the table on stdout

results/<method>/<run>/eval.jsonl holds one record per checkpoint: Holosoma's tracking metrics, falls and tracking errors of 2048
deterministic 20-s episodes. Time is training time, as in XMimic: start-up and one-time compilation are excluded for every
method (see training_seconds).

The target is Holosoma's own bar for its FastSAC preset (its nightly test: Episode/rew_tracking_lin_vel >= 0.95 and
Episode/rew_tracking_ang_vel >= 0.8), here on deterministic evaluations, held for three consecutive checkpoints. Colors follow
XMimic's release: XSoma in teal, FastSAC and PPO in grays.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS_V1 = ("xsoma_4gpu", "xsoma_3gpu", "xsoma_2gpu", "xsoma", "fast_sac", "ppo")
METHODS_V2 = ("xsoma_v2_4gpu", "xsoma_v2_3gpu", "xsoma_v2_2gpu", "xsoma_v2_1gpu", "xsoma_4gpu", "xsoma", "fast_sac", "ppo")
METHODS_V3 = ("xsoma_v3_4gpu", "xsoma_v3_1gpu", "xsoma_v2_4gpu", "xsoma_v2_1gpu", "xsoma_4gpu", "xsoma", "fast_sac", "ppo")
V2_LONG = {"xsoma_v2_4gpu": "xsoma_v2_4gpu_15m", "xsoma_v2_3gpu": "xsoma_v2_3gpu_15m",
           "xsoma_v2_2gpu": "xsoma_v2_2gpu_15m", "xsoma_v2_1gpu": "xsoma_v2_1gpu_15m"}
EXTRA_LOAD = ("xsoma_v2_4gpu_primed", "xsoma_v2_3gpu_primed", "xsoma_v2_1gpu_primed",
              "xsoma_v1_4gpu_fine", "xsoma_v1_1gpu_fine")
LABEL = {
    "xsoma_v3_4gpu": "XSoma v3, 4 GPUs", "xsoma_v3_1gpu": "XSoma v3, 1 GPU",
    "xsoma_v2_4gpu": "XSoma v2, 4 GPUs", "xsoma_v2_3gpu": "XSoma v2, 3 GPUs",
    "xsoma_v2_2gpu": "XSoma v2, 2 GPUs", "xsoma_v2_1gpu": "XSoma v2, 1 GPU",
    "xsoma_v2_4gpu_15m": "XSoma v2, 4 GPUs", "xsoma_v2_3gpu_15m": "XSoma v2, 3 GPUs",
    "xsoma_v2_2gpu_15m": "XSoma v2, 2 GPUs", "xsoma_v2_1gpu_15m": "XSoma v2, 1 GPU",
    "xsoma_4gpu": "XSoma, 4 GPUs", "xsoma_3gpu": "XSoma, 3 GPUs", "xsoma_2gpu": "XSoma, 2 GPUs", "xsoma": "XSoma",
    "fast_sac": "Holosoma FastSAC", "ppo": "Holosoma PPO",
}
GPUS = {"xsoma_4gpu": 4, "xsoma_3gpu": 3, "xsoma_2gpu": 2,
        "xsoma_v3_4gpu": 4, "xsoma_v3_1gpu": 1,
        "xsoma_v2_4gpu": 4, "xsoma_v2_3gpu": 3, "xsoma_v2_2gpu": 2, "xsoma_v2_1gpu": 1,
        "xsoma_v2_4gpu_15m": 4, "xsoma_v2_3gpu_15m": 3, "xsoma_v2_2gpu_15m": 2, "xsoma_v2_1gpu_15m": 1}
LONG = {"fast_sac": "fast_sac_full", "ppo": "ppo_full"}
TARGET = {"rew_tracking_lin_vel": 0.95, "rew_tracking_ang_vel": 0.8}
STEPS_PER = {
    "xsoma_4gpu": 1, "xsoma_3gpu": 1, "xsoma_2gpu": 1, "xsoma": 1,
    "xsoma_v3_4gpu": 1, "xsoma_v3_1gpu": 1,
    "xsoma_v2_4gpu": 1, "xsoma_v2_3gpu": 1, "xsoma_v2_2gpu": 1, "xsoma_v2_1gpu": 1,
    "xsoma_v2_4gpu_15m": 1, "xsoma_v2_3gpu_15m": 1, "xsoma_v2_2gpu_15m": 1, "xsoma_v2_1gpu_15m": 1,
    "xsoma_v2_4gpu_primed": 1, "xsoma_v2_3gpu_primed": 1, "xsoma_v2_1gpu_primed": 1,
    "xsoma_v1_4gpu_fine": 1, "xsoma_v1_1gpu_fine": 1,
    "fast_sac": 4096, "fast_sac_full": 4096, "ppo": 24 * 4096, "ppo_full": 24 * 4096,
}
HELD = 3
BUDGET = 15.0  # minutes shown: every method's comparison is decided within them
METRICS = (("rew_tracking_lin_vel", "Velocity tracking", "Holosoma's Episode/rew_tracking_lin_vel (max 2.0); dashed: the target", 0.95),
           ("err_v", "Velocity error", "m/s, mean |command - velocity| while upright", None),
           ("success", "Episodes without a fall", "share of 2048 episodes of 20 s", None))  # fmt: skip
THEMES = {
    "light": dict(surface="#ffffff", ink="#1d1d1f", ink2="#48484e", muted="#8e8e93", grid="#e5e5ea", axis="#c7c7cc",
                  xsoma="#0db3c1", xsoma_2gpu="#009aa8", xsoma_3gpu="#00818f", xsoma_4gpu="#006977",
                  xsoma_v3_1gpu="#0db3c1", xsoma_v3_4gpu="#006977",
                  xsoma_v2_1gpu="#0db3c1", xsoma_v2_2gpu="#009aa8", xsoma_v2_3gpu="#00818f", xsoma_v2_4gpu="#006977",
                  xsoma_v2_1gpu_15m="#0db3c1", xsoma_v2_2gpu_15m="#009aa8", xsoma_v2_3gpu_15m="#00818f", xsoma_v2_4gpu_15m="#006977",
                  v2_1gpu="#65a8b0", v2_4gpu="#367a85",
                  v1_1gpu="#9cb4b9", v1_4gpu="#6a848a", fast_sac="#3d3d40", ppo="#c3c3c8"),
    "dark": dict(surface="#0d1117", ink="#f0f6fc", ink2="#c9d1d9", muted="#8b949e", grid="#21262d", axis="#30363d",
                 xsoma="#008492", xsoma_2gpu="#009aa8", xsoma_3gpu="#00b0be", xsoma_4gpu="#36c6d4",
                 xsoma_v3_1gpu="#0095a3", xsoma_v3_4gpu="#36c6d4",
                 xsoma_v2_1gpu="#008492", xsoma_v2_2gpu="#009aa8", xsoma_v2_3gpu="#00b0be", xsoma_v2_4gpu="#36c6d4",
                 xsoma_v2_1gpu_15m="#008492", xsoma_v2_2gpu_15m="#009aa8", xsoma_v2_3gpu_15m="#00b0be", xsoma_v2_4gpu_15m="#36c6d4",
                 v2_1gpu="#3b7882", v2_4gpu="#6baab4",
                 v1_1gpu="#476168", v1_4gpu="#738f96", fast_sac="#f1f1f6", ppo="#525256"),
}  # fmt: skip
FONT = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


# ---------------------------------------------------------------- data
def training_seconds(run, rows):
    """Each checkpoint's training time (s), start-up and one-time compilation excluded."""
    if all("train_s" in r for r in rows):  # recorded with the checkpoint
        return [r["train_s"] for r in rows]
    if os.path.exists(os.path.join(run, "log.jsonl")):
        startup = float(np.median([r["wall_s"] - r["train_s"] for r in map(json.loads, open(os.path.join(run, "log.jsonl")))]))
        return [r["wall_s"] - startup for r in rows]
    if os.path.exists(os.path.join(run, "train_log.csv")):
        it, total = np.loadtxt(os.path.join(run, "train_log.csv"), delimiter=",", skiprows=1, unpack=True)
        pace = float(np.median(np.diff(total[:21]) / np.diff(it[:21])))  # seconds per iteration, steady
        excess = total[0] - pace * (it[0] + 1)  # the first logged interval covers iterations 0 to it[0]
        return [float(np.interp(r["steps"], it, total)) - excess for r in rows]  # Holosoma's steps are iterations
    return [r["wall_s"] for r in rows]  # no log: time since launch


CURVE_ORDER_V1 = ("fast_sac", "ppo", "xsoma", "xsoma_2gpu", "xsoma_3gpu", "xsoma_4gpu")
CURVE_ORDER_V2 = ("fast_sac", "ppo", "xsoma", "xsoma_4gpu", "xsoma_v2_1gpu_15m", "xsoma_v2_3gpu_15m", "xsoma_v2_4gpu_15m")
CURVE_ORDER_V3 = ("fast_sac", "ppo", "xsoma", "xsoma_4gpu", "xsoma_v2_1gpu_15m", "xsoma_v2_4gpu_15m", "xsoma_v3_1gpu", "xsoma_v3_4gpu")


def color_of(m, t, has_v2=False, has_v3=False):
    if has_v2 and m == "xsoma":
        return t["v1_1gpu"]
    if has_v2 and m == "xsoma_4gpu":
        return t["v1_4gpu"]
    if has_v3 and m in ("xsoma_v2_1gpu", "xsoma_v2_1gpu_15m"):
        return t["v2_1gpu"]
    if has_v3 and m in ("xsoma_v2_4gpu", "xsoma_v2_4gpu_15m"):
        return t["v2_4gpu"]
    return t[m]


def spread(times, in_sec=False):
    """The range of the runs' times, or "every run" when they agree."""
    if in_sec:
        fmt = ".2f" if max(times) * 60 < 5.0 else ".1f"
        lo, hi = f"{min(times) * 60:{fmt}}", f"{max(times) * 60:{fmt}}"
    else:
        lo, hi = f"{min(times):.2f}", f"{max(times):.2f}"
    return "every run" if lo == hi else f"{lo}–{hi}"


def fmt_time(minutes, has_v2=False):
    if has_v2 and minutes < 1.0:
        sec = minutes * 60.0
        if sec < 5.0:
            return f"{sec:.2f} s"
        return f"{sec:.1f} s" if sec < 20 else f"{sec:.0f} s"
    return f"{minutes:.2f} min"


def never_end(summary, m):
    long = summary.get(LONG.get(m))
    return long["end"] if long and not long["held"] else summary[m]["end"]


def name(m, present, has_v2=False):
    """A method's label; v1 methods say v1 once v2 methods are shown next to them."""
    if has_v2:
        if m == "xsoma":
            return "XSoma v1, 1 GPU"
        if m == "xsoma_4gpu":
            return "XSoma v1, 4 GPUs"
    return "XSoma, 1 GPU" if m == "xsoma" and any(GPUS.get(k, 1) > 1 for k in present) else LABEL[m]


def load_results(root=os.path.join(ROOT, "results")):
    """{method: [rows of each run, sorted by training time]}."""
    out = {}
    all_keys = tuple(dict.fromkeys(METHODS_V1 + METHODS_V2 + METHODS_V3 + tuple(V2_LONG.values()) + tuple(LONG.values()) + EXTRA_LOAD))
    for m in all_keys:
        runs = []
        for path in sorted(glob.glob(os.path.join(root, m, "*", "eval.jsonl"))):
            rows = [json.loads(line) for line in open(path)]
            for r, t in zip(rows, training_seconds(os.path.dirname(path), rows)):
                r["train_s"], r["min"] = t, t / 60
            runs.append(sorted(rows, key=lambda r: r["min"]))
        if runs:
            out[m] = runs
    return out


def meets(r):
    return all(r[k] >= v for k, v in TARGET.items())


def target_row(rows, held=HELD):
    """The first checkpoint from which `held` consecutive checkpoints meet the target."""
    ok = [meets(r) for r in rows]
    return next((rows[i] for i in range(len(rows) - held + 1) if all(ok[i : i + held])), None)


def time_to_target(rows, held=HELD):
    """Training minutes of the first checkpoint from which `held` consecutive checkpoints meet the target."""
    r = target_row(rows, held)
    return None if r is None else r["min"]


def value_at(rows, key, minute):
    """A run's metric after some minutes of training: its last checkpoint at or before then (None if the run ended earlier)."""
    before = [r for r in rows if r["min"] <= minute]
    return before[-1][key] if before and rows[-1]["min"] >= minute - 1.0 else None


def summarize(results):
    out = {}
    for m, runs in results.items():
        held = [time_to_target(rows) for rows in runs]
        first = [time_to_target(rows, 1) for rows in runs]
        steps = [r["steps"] * STEPS_PER[m] for r in (target_row(rows) for rows in runs) if r is not None]
        out[m] = {"runs": len(runs), "held": [x for x in held if x is not None], "first": [x for x in first if x is not None],
                  "steps": steps, "end": float(np.mean([rows[-1]["min"] for rows in runs])),
                  **{f"{k}@end": float(np.mean([rows[-1][k] for rows in runs])) for k in ("err_v", "err_w", "success", "rew_tracking_lin_vel")},
                  **{f"{k}@{t}": float(np.mean([value_at(rows, k, t) for rows in runs])) for k in ("err_v", "err_w", "success", "rew_tracking_lin_vel")
                     for t in (10, BUDGET, 20, 60) if all(value_at(rows, k, t) is not None for rows in runs)}}  # fmt: skip
    return out


def curve(runs, key, grid):
    """Per-run values on the grid, linear between checkpoints (NaN outside a run's first and last checkpoint)."""
    out = []
    for rows in runs:
        t = np.asarray([r["min"] for r in rows])
        v = np.asarray([r[key] for r in rows])
        out.append(np.where((grid >= t[0]) & (grid <= t[-1]), np.interp(grid, t, v), np.nan))
    return np.asarray(out)


# ---------------------------------------------------------------- drawing
def setup(theme):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 11, "svg.fonttype": "none"})
    return THEMES[theme]


def style_axes(ax, t, grid_axis="y"):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0)
    ax.grid(axis=grid_axis, color=t["grid"], lw=1.0)
    ax.set_axisbelow(True)


def rounded_bar(ax, y, value, height, color, radius_px=4.0):
    """A horizontal bar from 0 with a 4 px rounded data end, square at the baseline."""
    x_per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / ax.get_window_extent().width
    y_per_px = (ax.get_ylim()[0] - ax.get_ylim()[1]) / ax.get_window_extent().height
    rx, ry = min(radius_px * x_per_px, value / 2), min(radius_px * abs(y_per_px), height / 2)
    y0, y1 = y - height / 2, y + height / 2
    verts = [(0, y0), (value - rx, y0), (value, y0), (value, y0 + ry), (value, y1 - ry), (value, y1), (value - rx, y1), (0, y1), (0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=2))


def learning_curves(results, theme, out, has_v2=False, has_v3=False):
    t = setup(theme)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), facecolor=t["surface"])
    grid_15m = np.unique(np.concatenate([np.linspace(0, 0.4, 81), np.linspace(0.4, BUDGET, 441)]))
    grid_fast = np.linspace(0, 15.0 / 60.0 if has_v3 else 1.0, 241)  # in minutes
    order = CURVE_ORDER_V3 if has_v3 else (CURVE_ORDER_V2 if has_v2 else CURVE_ORDER_V1)
    fast_of = {v: k for k, v in V2_LONG.items()}
    v1_fine = {"xsoma": "xsoma_v1_1gpu_fine", "xsoma_4gpu": "xsoma_v1_4gpu_fine"}
    for idx_ax, (ax, (key, title, sub, line)) in enumerate(zip(axes, METRICS)):
        style_axes(ax, t)
        is_fast = has_v2 and idx_ax == 0
        grid = grid_fast if is_fast else grid_15m
        for m in order:  # baselines first, v1, v2, v3 on top
            if m not in results:
                continue
            if not is_fast and m.startswith("xsoma_v3_"):
                continue  # v3 fine-grid runs end at 15-17 s; show full 15-min trajectories on panels 2-3
            runs = results[m]
            # Prepend real fine-grid early checkpoints so early curves show true sub-second resolution
            f_key = fast_of.get(m) or (v1_fine.get(m) if is_fast else None)
            if f_key and f_key in results:
                f_runs = results[f_key]
                stitched = []
                for idx, long_rows in enumerate(runs):
                    f_rows = f_runs[idx % len(f_runs)]
                    t_cut = f_rows[-1]["min"]
                    tail = [r for r in long_rows if r["min"] > t_cut + 1e-4]
                    stitched.append(f_rows + tail)
                runs = stitched
            v = curve(runs, key, grid)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean, lo, hi = np.nanmean(v, 0), np.nanmin(v, 0), np.nanmax(v, 0)
            live = ~np.isnan(v).any(0)
            if not np.any(live):
                continue
            col = color_of(m, t, has_v2=has_v2, has_v3=has_v3)
            xg = grid[live] * 60.0 if is_fast else grid[live]
            ax.fill_between(xg, lo[live], hi[live], color=col, alpha=0.13, lw=0, zorder=2)
            ax.plot(xg, mean[live], color=col, lw=2.2 if m.startswith("xsoma_v3_") else 1.9,
                    solid_capstyle="round", solid_joinstyle="round", zorder=4 if m.startswith("xsoma_v3_") else 3,
                    label=name(m, results, has_v2=has_v2))
        if line is not None:
            ax.axhline(line, color=t["muted"], lw=1.0, ls=(0, (4, 3)), zorder=1)
        if is_fast:
            if has_v3:
                ax.set_xlim(0, 15)
                ax.set_xticks([0, 3, 6, 9, 12, 15])
                ax.set_title("Velocity tracking (first 15 s)", loc="left", color=t["ink"], fontsize=11.5, pad=18)
            else:
                ax.set_xlim(0, 60)
                ax.set_xticks([0, 15, 30, 45, 60])
                ax.set_title("Velocity tracking (first 60 s)", loc="left", color=t["ink"], fontsize=11.5, pad=18)
            ax.set_ylim(0, 1.75)
            ax.set_xlabel("seconds of training", color=t["ink2"], fontsize=10)
        else:
            ax.set_xlim(0, BUDGET)
            ax.set_xticks(np.arange(0, BUDGET + 1, 5))
            ax.set_title(title + (" (15 min)" if has_v2 else ""), loc="left", color=t["ink"], fontsize=11.5, pad=18)
            ax.set_xlabel("minutes of training", color=t["ink2"], fontsize=10)
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=t["muted"], fontsize=9, va="bottom")
        if key == "success":
            ax.set_ylim(0, 1.0)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        if key == "err_v":
            ax.set_ylim(0, 1.2)
    seen = {}
    for ax in axes:
        for h, lb in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lb, h)
    want = [name(m, results, has_v2=has_v2) for m in order if m in results]
    labels = [lb for lb in dict.fromkeys(want) if lb in seen]
    handles = [seen[lb] for lb in labels]
    ncols = 4 if len(labels) > 7 else len(labels)
    fig.legend(handles, labels, loc="lower center", ncol=ncols, frameon=False, fontsize=9.3, labelcolor=t["ink"], bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.6, handlelength=1.8)  # fmt: skip
    fig.text(0.008, 0.965, "Learning curves on H100 GPUs", ha="left", va="center", color=t["ink"], fontsize=13.5, fontweight="bold")
    fig.text(0.008, 0.905, "deterministic evaluation of every checkpoint; line: mean over runs, band: min to max", ha="left", va="center",
             color=t["ink2"], fontsize=10)  # fmt: skip
    fig.tight_layout(rect=(0, 0.11 if ncols < len(labels) else 0.07, 1, 0.86), w_pad=2.5)
    fig.savefig(os.path.join(out, f"learning_curves{'_dark' if theme == 'dark' else ''}.png"), dpi=200, facecolor=t["surface"])
    plt.close(fig)


def time_to_target_figure(summary, theme, out, has_v2=False, has_v3=False):
    t = setup(theme)
    methods = METHODS_V3 if has_v3 else (METHODS_V2 if has_v2 else METHODS_V1)
    keys = [m for m in methods if m in summary]
    n = len(keys)
    times = [x for m in keys for x in summary[m]["held"]]
    top = max(11.5, float(np.ceil(max(times, default=10.0) + 0.8))) if has_v2 else max(BUDGET, 5 * np.ceil((max(times, default=10.0) + 3) / 5))
    fig_h = 1.3 + (0.48 if has_v2 else 0.62) * n
    fig = plt.figure(figsize=(9.0, fig_h), facecolor=t["surface"])
    left_in = 2.05 if has_v2 else 1.98
    right_in = 2.05 if has_v2 else 1.44
    left, right = left_in / 9.0, right_in / 9.0
    bottom, top_m = 0.58 / fig_h, 0.98 / fig_h
    ax = fig.add_axes((left, bottom, 1 - left - right, 1 - bottom - top_m))
    style_axes(ax, t, grid_axis="x")
    ax.set_xlim(0, top)
    ax.set_ylim(n - 0.5, -0.5)
    fig.canvas.draw()
    col_tr = blended_transform_factory(ax.transAxes, ax.transData)
    axw = (1 - left - right) * 9.0
    x_mean, x_speed = 1 + 0.17 / axw, 1 + 1.15 / axw
    ref = float(np.mean(summary["fast_sac"]["held"])) if summary.get("fast_sac", {}).get("held") else None
    for i, m in enumerate(keys):
        s = summary[m]
        c = color_of(m, t, has_v2=has_v2, has_v3=has_v3)
        runs = f"{s['runs']} run" + ("s" if s["runs"] > 1 else "")
        if s["held"]:
            mean = float(np.mean(s["held"]))
            bar_w = max(mean, top * 0.008) if has_v2 else mean
            rounded_bar(ax, i, bar_w, 0.52 if has_v2 else 0.5, c)
            ax.scatter(s["held"], [i] * len(s["held"]), s=26 if has_v2 else 34,
                       facecolor=t["surface"] if has_v2 else c, edgecolors=t["ink"] if has_v2 else t["surface"],
                       linewidths=1.2 if has_v2 else 2.0, zorder=3)
            if has_v2:
                ax.text(x_mean, i, fmt_time(mean, has_v2=True), transform=col_tr, va="center", ha="left",
                        color=t["ink"], fontsize=11, fontweight="bold", clip_on=False)
                if ref:
                    sp = ref / mean
                    sp_txt = f"{sp:.0f}×" if sp >= 50 else (f"{sp:.1f}×" if abs(sp - 1) >= 0.05 else f"{sp:.2f}×")
                    ax.text(x_speed, i, sp_txt, transform=col_tr, va="center", ha="left", color=t["ink2"], fontsize=11, clip_on=False)
            else:
                label = f"{mean:.2f} min" + (f"   ({len(s['held'])} of {runs})" if len(s["held"]) < s["runs"] else "")
                ax.text(max(s["held"]) + top * 0.02, i, label, va="center", ha="left", color=t["ink"], fontsize=10.5)
        else:
            ax.text(top * 0.015, i, f"not reached in {5 * round(never_end(summary, m) / 5):.0f} min ({runs})", va="center", ha="left",
                    color=t["ink2"], fontsize=10.5)  # fmt: skip
    if has_v2:
        ax.text(x_mean, -0.82, "mean", transform=col_tr, va="center", ha="left", color=t["muted"], fontsize=9.5, clip_on=False)
        ax.text(x_speed, -0.82, "speedup", transform=col_tr, va="center", ha="left", color=t["muted"], fontsize=9.5, clip_on=False)
        # Zoom inset for sub-minute v3 & v2 rows in the open upper-right quadrant
        zoom_keys = [m for m in keys if (m.startswith("xsoma_v3_") or m.startswith("xsoma_v2_")) and summary[m]["held"]]
        if len(zoom_keys) >= 2 and max(max(summary[m]["held"]) for m in zoom_keys) * 60.0 < 30.0:
            inset = ax.inset_axes([0.36, 0.49, 0.61, 0.48])
            inset.set_facecolor(t["surface"])
            for spn in inset.spines.values():
                spn.set_color(t["grid"])
                spn.set_linewidth(1.0)
            inset.spines["top"].set_visible(False)
            inset.spines["right"].set_visible(False)
            z_max_s = max(max(summary[m]["held"]) for m in zoom_keys) * 60.0
            inset_top = float(np.ceil((z_max_s + 0.5) / 1.0) * 1.0)
            inset.set_xlim(0, inset_top)
            inset.set_ylim(len(zoom_keys) - 0.55, -0.55)
            inset.grid(axis="x", color=t["grid"], lw=0.8)
            inset.set_axisbelow(True)
            fig.canvas.draw()
            for j, m in enumerate(zoom_keys):
                secs = [x * 60.0 for x in summary[m]["held"]]
                mean_s = float(np.mean(secs))
                rounded_bar(inset, j, mean_s, 0.54, color_of(m, t, has_v2=True, has_v3=has_v3), radius_px=3.0)
                inset.scatter(secs, [j] * len(secs), s=22, facecolor=t["surface"], edgecolors=t["ink"], linewidths=1.0, zorder=3)
            z_lbls = [(("v3 " if m.startswith("xsoma_v3_") else "v2 ") if has_v3 else "") + f"{GPUS[m]} GPU" + ("s" if GPUS[m] > 1 else "") for m in zoom_keys]
            inset.set_yticks(range(len(zoom_keys)), z_lbls, color=t["ink2"], fontsize=8.6)
            inset.tick_params(axis="both", length=0, colors=t["ink2"], labelsize=8.6)
            inset.set_xlabel("zoom: XSoma v3 & v2 (seconds)" if has_v3 else "zoom: XSoma v2 (seconds)", color=t["muted"], fontsize=8.8, labelpad=2)
    ax.set_yticks(range(n), [name(m, keys, has_v2=has_v2) for m in keys], color=t["ink"], fontsize=11)
    ax.tick_params(axis="y", pad=8)
    ax.set_xticks(np.arange(0, top + 0.1, 2 if has_v2 else 5))
    ax.set_xlabel("minutes of training (start-up and compilation excluded)", color=t["ink2"], fontsize=10)
    fig.text(0.012, 1 - 0.30 / fig_h, "Time to Holosoma's FastSAC bar on H100 GPUs", ha="left", va="center", color=t["ink"], fontsize=13.5,
             fontweight="bold")  # fmt: skip
    sub = ("velocity tracking ≥ 0.95 and yaw ≥ 0.8 held ×3 (v3 & v2 on fine grid, v1 & baselines on 15 s grid); dots: runs"
           if has_v3 else
           ("velocity tracking ≥ 0.95 and yaw ≥ 0.8 held ×3 (v2 on fine checkpoint grid, v1 & baselines on 15 s grid); dots: runs"
            if has_v2 else
            "velocity tracking ≥ 0.95 and yaw-rate tracking ≥ 0.8 (Holosoma's nightly test), held for 3 checkpoints; dots: runs"))
    fig.text(0.012, 1 - 0.58 / fig_h, sub, ha="left", va="center", color=t["ink2"], fontsize=9.8 if has_v2 else 10)
    fig.savefig(os.path.join(out, f"time_to_target{'_dark' if theme == 'dark' else ''}.png"), dpi=200, facecolor=t["surface"])
    plt.close(fig)


def table(summary, has_v2=False, has_v3=False):
    ref = float(np.mean(summary["fast_sac"]["held"])) if summary.get("fast_sac", {}).get("held") else None
    methods = METHODS_V3 if has_v3 else (METHODS_V2 if has_v2 else METHODS_V1)
    unit = "s" if has_v2 else "min"
    lines = [f"| method | runs | time to target ({unit}) | speedup | env steps to target | end velocity error, falls |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for m in methods:
        if m not in summary:
            continue
        s = summary[m]
        if s["held"]:
            if has_v2:
                mean_s = np.mean(s["held"]) * 60
                fmt = ".2f" if mean_s < 5.0 else ".1f"
                tt = f"{mean_s:{fmt}} ({spread(s['held'], in_sec=True)})" if len(s["held"]) > 1 else f"{s['held'][0] * 60:{fmt}}"
            else:
                tt = f"{np.mean(s['held']):.2f} ({spread(s['held'])})" if len(s["held"]) > 1 else f"{s['held'][0]:.2f}"
            tt += f", {len(s['held'])} of {s['runs']} runs" if len(s["held"]) < s["runs"] else ""
        else:
            tt = f"not within {5 * round(never_end(summary, m) / 5):.0f} min"
        sp_val = ref / np.mean(s["held"]) if ref and s["held"] and len(s["held"]) == s["runs"] else None
        sp = (f"{sp_val:.0f}×" if sp_val >= 50 else f"{sp_val:.1f}×") if sp_val else "–"
        st = f"{np.mean(s['steps']) / 1e6:.2f} M" if (has_v2 and s["steps"] and np.mean(s["steps"]) < 1e6) else (f"{np.mean(s['steps']) / 1e6:.1f} M" if (has_v2 and s["steps"]) else (f"{np.mean(s['steps']) / 1e6:.0f} M" if s["steps"] else "–"))
        s15 = summary.get(V2_LONG.get(m, ""), s)
        if f"err_v@{BUDGET}" in s15:
            at = f"{s15[f'err_v@{BUDGET}']:.2f} m/s, {100 * (1 - s15[f'success@{BUDGET}']):.1f} %"
        elif m.startswith("xsoma_v3_"):
            at = f"{s['err_v@end']:.2f} m/s, {100 * (1 - s['success@end']):.1f} % (at {s['end']*60:.0f} s)"
        else:
            at = "–"
        lines.append(f"| {name(m, summary, has_v2=has_v2)} | {s['runs']} | {tt} | {sp} | {st} | {at} |")
    return "\n".join(lines)


def layouts_table(root=os.path.join(ROOT, "results")):
    """XSoma on 1 to 4 GPUs (results/xsoma and results/xsoma_<n>gpu): speed from log.jsonl, time to target from eval.jsonl."""
    keys = [k for k in ("xsoma", "xsoma_2gpu", "xsoma_3gpu", "xsoma_4gpu") if os.path.isdir(os.path.join(root, k))]
    rows = {}
    for k in keys:
        runs = []
        for path in sorted(glob.glob(os.path.join(root, k, "*", "eval.jsonl"))):
            ev = [json.loads(line) for line in open(path)]
            for r, t in zip(ev, training_seconds(os.path.dirname(path), ev)):
                r["min"] = t / 60
            log = [json.loads(line) for line in open(os.path.join(os.path.dirname(path), "log.jsonl"))]
            cfg = json.load(open(os.path.join(os.path.dirname(path), "config.json")))
            learners = int(cfg.get("learners") or 0) or max(GPUS.get(k, 1) - 1, 1)  # 0: every GPU but the actor's
            steps = learners * -(-int(cfg["pi_updates"]) // learners) if cfg.get("layout", "1GPU") != "1GPU" else int(cfg["pi_updates"])
            runs.append((time_to_target(sorted(ev, key=lambda r: r["min"])), log[-1]["it"] / log[-1]["train_s"], log[-1]["env_steps"] / log[-1]["train_s"], steps))
        rows[k] = runs
    one = float(np.mean([r[0] for r in rows["xsoma"] if r[0] is not None])) if "xsoma" in rows else None
    lines = ["| GPUs | runs | iterations/s | env steps/s | policy updates per iteration | time to target (min) | speedup over 1 GPU |",
             "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, runs in rows.items():
        held = [r[0] for r in runs if r[0] is not None]
        n = 1 if k == "xsoma" else int(k.split("_")[1][:-3])
        tt = f"{np.mean(held):.2f} ({spread(held)})" if held else "–"
        lines.append(f"| {n} | {len(runs)} | {np.mean([r[1] for r in runs]):.1f} | {np.mean([r[2] for r in runs]) / 1e3:.0f} k | {runs[0][3]} | {tt} | "
                     f"{one / np.mean(held):.1f}× |" if held and one else "–")  # fmt: skip
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="The README's figures and results table.")
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--figures", default=os.path.join(ROOT, "figures"))
    a = p.parse_args()
    os.makedirs(a.figures, exist_ok=True)
    results = load_results(a.results)
    summary = summarize(results)
    has_v3 = any(m.startswith("xsoma_v3_") for m in results)
    has_v2 = has_v3 or any(m.startswith("xsoma_v2_") for m in results)
    for theme in ("light", "dark"):
        learning_curves(results, theme, a.figures, has_v2=has_v2, has_v3=has_v3)
        time_to_target_figure(summary, theme, a.figures, has_v2=has_v2, has_v3=has_v3)
    print(table(summary, has_v2=has_v2, has_v3=has_v3))
    print()
    print(layouts_table(a.results))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
