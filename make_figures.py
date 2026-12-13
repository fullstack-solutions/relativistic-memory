"""Figures from the saved final results (no training is run).

Reads results/stage_{a,b}_final_seed{0,1,2}_{method}.json and writes into figures/:
  fig1_stage_a_accuracy   Stage A average accuracy per stream step (mean ± std over seeds)
  fig2_stage_b_perplexity Stage B average perplexity per stream step (mean ± std over seeds)
  fig3_memory_lifecycle   bytes in use per stream step against the memory cap, both stages
Each figure is saved as 300-DPI PNG and as PDF, with a CSV of the plotted values.

Run:  python3 make_figures.py
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
SEEDS = [0, 1, 2]

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

# One fixed color and marker per method, the same in every figure.
STYLE = {
    "relativistic": ("Relativistic (frozen base)", "#257de0", "o"),
    "lora_router": ("LoRA + router", "#f47230", "s"),
    "replay": ("Replay", "#00b894", "^"),
    "finetune": ("Fine-tune", "#f2a600", "v"),
    "relativistic_trainable_base": ("Relativistic (trainable base)", "#ee7fac", "D"),
    "growth": ("Growth", "#008a17", "P"),
    "ewc": ("EWC", "#6a4ce2", "X"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load(stage, method):
    runs = []
    for seed in SEEDS:
        with open(os.path.join(RESULTS, f"stage_{stage}_final_seed{seed}_{method}.json")) as f:
            runs.append(json.load(f))
    return runs


def stage_a_curve(runs):
    """Average accuracy (%) over the tasks seen so far, per step and seed."""
    per_seed = []
    for r in runs:
        per_seed.append([100 * np.mean([v for v in row if v is not None]) for row in r["acc_matrix"]])
    return np.array(per_seed)


def stage_b_curve(runs):
    """Average perplexity over the domains seen so far, per step and seed."""
    return np.array([[np.mean(list(row.values())) for row in r["ppl_matrix"]] for r in runs])


def first_eviction_step(runs):
    """1-based step at which LoRA + router first had to evict a block (the memory wall)."""
    steps = []
    for r in runs:
        steps.append(next(i + 1 for i, e in enumerate(r["log"]) if e["events"]))
    assert len(set(steps)) == 1, steps
    return steps[0]


def style_axes(ax, xlabel, ylabel, n_steps, tick_every=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0.5, n_steps + 0.5)
    ax.set_xticks(range(1, n_steps + 1, tick_every or (1 if n_steps <= 12 else 2)))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_band(ax, x, data, method, label=True):
    name, color, marker = STYLE[method]
    mean, std = data.mean(0), data.std(0)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=1.6, marker=marker, markersize=4,
            markeredgecolor="white", markeredgewidth=0.6, label=name if label else None, zorder=3)
    return mean


def end_labels(ax, x_end, items, min_gap):
    """Direct labels at the right end of each line, nudged apart so they do not overlap.
    items: list of (y, text). Text uses the text color; the line's marker carries identity."""
    items = sorted(items)
    placed = []
    for y, text in items:
        if placed and y - placed[-1][0] < min_gap:
            y = placed[-1][0] + min_gap
        placed.append((y, text))
    for y, text in placed:
        ax.annotate(text, xy=(x_end, y), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7.5, color=TEXT, annotation_clip=False)


def return_marks(ax, steps):
    for s in steps:
        ax.annotate("↺", xy=(s, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 1),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT_2,
                    annotation_clip=False)


def wall_line(ax, step, text):
    ax.axvline(step, color=TEXT_2, linewidth=1.0, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(text, xy=(step, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -2),
                textcoords="offset points", va="top", ha="left", fontsize=7.5, color=TEXT_2)


def cap_line(ax, y, text):
    ax.axhline(y, color=TEXT_2, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
    ax.annotate(text, xy=(0.0, y), xycoords=("axes fraction", "data"), xytext=(4, 3),
                textcoords="offset points", va="bottom", ha="left", fontsize=7.5, color=TEXT_2)


def save(fig, name, header, rows):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(FIGURES, name + "_data.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------- figure 1 ----------------

def fig1():
    methods = ["relativistic", "lora_router", "replay", "finetune"]
    curves = {m: stage_a_curve(load("a", m)) for m in methods}
    wall = first_eviction_step(load("a", "lora_router"))
    n = curves["relativistic"].shape[1]
    x = np.arange(1, n + 1)
    revisits = [i + 1 for i, k in enumerate(load("a", "relativistic")[0]["stream"]) if k in load("a", "relativistic")[0]["stream"][:i]]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = []
    for m in methods:
        mean = plot_band(ax, x, curves[m], m)
        labels.append((mean[-1], f"{STYLE[m][0]}  {mean[-1]:.1f}%"))
    wall_line(ax, wall, f"LoRA + router at the 725 KB cap: first eviction (step {wall})")
    return_marks(ax, revisits)
    style_axes(ax, "Stream step (↺ = a task returns)", "Average accuracy over tasks seen (%)", n)
    ax.set_ylim(0, 100)
    ax.set_title("Stage A: Split CIFAR-100, class-incremental, 725 KB memory cap", loc="left", color=TEXT, pad=14)
    end_labels(ax, n, labels, min_gap=5.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))

    rows = [[s] + [f"{curves[m][:, s - 1].mean():.3f}" for m in methods] + [f"{curves[m][:, s - 1].std():.3f}" for m in methods]
            for s in x]
    save(fig, "fig1_stage_a_accuracy", ["step"] + [m + "_mean" for m in methods] + [m + "_std" for m in methods], rows)


# ---------------- figure 2 ----------------

def fig2():
    methods = ["relativistic", "relativistic_trainable_base", "lora_router", "replay", "growth", "finetune"]
    curves = {m: stage_b_curve(load("b", m)) for m in methods}
    wall = first_eviction_step(load("b", "lora_router"))
    stream = load("b", "relativistic")[0]["stream"]
    n = len(stream)
    x = np.arange(1, n + 1)
    revisits = [i + 1 for i, d in enumerate(stream) if d in stream[:i]]

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for m in methods:
        plot_band(ax, x, curves[m], m)
    wall_line(ax, wall, f"LoRA + router at the 8.3 MB cap: first eviction (step {wall})")
    return_marks(ax, revisits)
    style_axes(ax, "Stream step (↺ = a domain returns)", "Average perplexity over domains seen (lower is better)", n)
    ax.set_title("Stage B: SmolLM-135M, 8 text domains, 8.3 MB memory cap", loc="left", color=TEXT, pad=14)
    ax.annotate("Bands are wide at the start because each seed learns the domains in a different order\n"
                "(step 1 is a different domain per seed, with different base perplexity).",
                xy=(1.0, 0.02), xycoords="axes fraction", ha="right", va="bottom", fontsize=7, color=TEXT_2)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, -0.17))

    rows = [[s] + [f"{curves[m][:, s - 1].mean():.4f}" for m in methods] + [f"{curves[m][:, s - 1].std():.4f}" for m in methods]
            for s in x]
    save(fig, "fig2_stage_b_perplexity", ["step"] + [m + "_mean" for m in methods] + [m + "_std" for m in methods], rows)


# ---------------- figure 3 ----------------

def lora_bytes(stage, run):
    """Bytes in use per step for LoRA + router, from its block count in the log.
    Stage A: float32 base (256 x 512 + 256) + float16 blocks (rank-8 delta, 5 signatures, 5 head rows).
    Stage B: float32 shared LoRA (rank 16) + float16 blocks (rank-8 LoRA on q, v + one signature)."""
    if stage == "a":
        cfg = run["config"]
        H, r = cfg["hidden"], cfg["rank"]
        fixed = 4 * (H * 512 + H)
        block = 2 * (H * r + r * 512 + 5 * 512 + 5 * H)
    else:
        fixed = 3_686_400
        block = 2 * 460_800 + 2 * 576
    used = [fixed + e["blocks"] * block for e in run["log"]]
    assert used[-1] == run["final_bytes"], (used[-1], run["final_bytes"])
    return used


def broken_marks(top, bottom):
    """Short diagonal marks on the left axis where the y-axis is broken."""
    kw = dict(color=TEXT_2, clip_on=False, linewidth=0.8)
    for ax, y in ((top, 0.0), (bottom, 1.0)):
        ax.plot((-0.015, 0.015), (y - 0.02, y + 0.02), transform=ax.transAxes, **kw)


def fig3():
    fig = plt.figure(figsize=(8.4, 3.8))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 3), hspace=0.08, wspace=0.75)
    table = []
    handles = None
    for col, stage, unit, div, title in [
        (0, "a", "KB", 1e3, "Stage A (Split CIFAR-100)"),
        (1, "b", "MB", 1e6, "Stage B (SmolLM-135M)"),
    ]:
        top = fig.add_subplot(grid[0, col])
        bottom = fig.add_subplot(grid[1, col], sharex=top)
        rel = load(stage, "relativistic")
        lora = load(stage, "lora_router")
        ewc = load(stage, "ewc")
        cap = rel[0]["budget_bytes"]
        n = len(rel[0]["log"])
        x = np.arange(1, n + 1)

        rel_b = np.array([[e["bytes"] for e in r["log"]] for r in rel]) / div
        lora_b = np.array([lora_bytes(stage, r) for r in lora]) / div
        ewc_b = np.array([[r["peak_bytes"]] * n for r in ewc]) / div    # constant: weights + Fisher + anchor

        plot_band(top, x, ewc_b, "ewc")
        plot_band(bottom, x, lora_b, "lora_router")
        rel_mean = plot_band(bottom, x, rel_b, "relativistic")
        if handles is None:
            h1, l1 = top.get_legend_handles_labels()
            h2, l2 = bottom.get_legend_handles_labels()
            handles = (h2 + h1, l2 + l1)

        cap_text = f"E_total cap = {cap / div:,.0f} {unit}" if stage == "a" else f"E_total cap = {cap / div:,.1f} {unit}"
        cap_line(bottom, cap / div, cap_text)
        e = ewc_b.mean()
        top.set_ylim(e * 0.93, e * 1.05)
        top.set_yticks([round(e, 0 if stage == "a" else 1)])
        low = min(rel_b.min(), lora_b.min())
        bottom.set_ylim(low * 0.9, cap / div * 1.12)

        style_axes(bottom, "Stream step", f"Memory in use ({unit})", n, tick_every=4 if n > 12 else 1)
        bottom.yaxis.set_label_coords(-0.17, 0.65)
        top.grid(axis="y", color=GRID, linewidth=0.6)
        top.spines["bottom"].set_visible(False)
        top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        broken_marks(top, bottom)
        top.set_title(title, loc="left", color=TEXT)

        over = e * div / cap
        end_labels(top, n, [(e, f"EWC  {over:.1f}× cap")], 1)
        end_labels(bottom, n, [(lora_b.mean(0)[-1], "LoRA + router"), (rel_mean[-1], "Relativistic")],
                   min_gap=(bottom.get_ylim()[1] - bottom.get_ylim()[0]) * 0.09)
        for s in x:
            table.append([stage.upper(), s, f"{rel_b[:, s - 1].mean() * div:.0f}", f"{lora_b[:, s - 1].mean() * div:.0f}",
                          f"{ewc_b[:, s - 1].mean() * div:.0f}", cap])

    fig.legend(*handles, loc="lower center", ncol=3, bbox_to_anchor=(0.47, -0.04))
    fig.suptitle("Memory in use against the cap (mean ± std over 3 seeds; y-axis broken above the cap)",
                 x=0.01, ha="left", color=TEXT, fontsize=10)
    fig.subplots_adjust(left=0.09, right=0.85, top=0.86, bottom=0.2)
    save(fig, "fig3_memory_lifecycle", ["stage", "step", "relativistic_bytes", "lora_router_bytes", "ewc_bytes", "cap_bytes"], table)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    for f in sorted(os.listdir(FIGURES)):
        print("saved", os.path.join("figures", f))
