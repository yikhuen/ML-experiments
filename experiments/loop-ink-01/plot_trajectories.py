"""Render the per-pass trajectory figures from the JSON the GPU runs produce.

Runs locally (the GPU worker only syncs back .json/.csv/.log):

    python experiments/loop-ink-01/plot_trajectories.py

Reads `deep_pass_probe.json` when present (p up to 24), otherwise `metrics.json`, and writes
PNGs into `figs/`. Colours are slots 1-2 of the validated categorical palette
(blue #2a78d6 = naive, orange #eb6834 = mitigated); every series is direct-labelled as well as
legended, so identity is never carried by colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
FIGS = HERE / "figs"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e5e4e0"
NAIVE_C = "#2a78d6"
MIT_C = "#eb6834"
MODES = (("naive", "naive", NAIVE_C), ("mitigated", "mitigated", MIT_C))

PANELS = [
    ("rms", "hidden-state RMS", "per-token RMS of the core output"),
    ("rel_delta", "relative change per pass", "||h_k - carry|| / ||carry||"),
    ("cos_prev", "cosine(h_k, h_k-1)", "consecutive-pass alignment"),
    ("cos_update", "cosine of successive updates", "< 0 = pass undid the previous update"),
    ("message_rms", "loop message RMS", "magnitude injected through the message gates"),
    ("mean_halt_depth", "mean effective passes", "passes a token actually consumed"),
]


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=3)
    if title:
        ax.set_title(title, color=INK, fontsize=10, pad=6, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=8)


def load() -> tuple[dict, str, list[int]]:
    probe = HERE / "deep_pass_probe.json"
    metrics = HERE / "metrics.json"
    if probe.exists():
        data = json.loads(probe.read_text())
        passes = [int(p) for p in data["naive"]]
        return data, "deep_pass_probe.json", sorted(passes)
    data = json.loads(metrics.read_text())
    return data, "metrics.json", sorted(int(p) for p in data["naive"])


def series_of(data, mode, depth, phase, key):
    """(pass indices, values) for one metric, or (None, None)."""
    entry = data[mode].get(str(depth))
    if not entry:
        return None, None
    traj = (entry.get("norm_stats") or {}).get("trajectory") or {}
    s = (traj.get(phase) or {}).get(key)
    if not s:
        return None, None
    if isinstance(s, dict):  # {"pass": [...], "value": [...]}
        return s["pass"], s["value"]
    return list(range(1, len(s) + 1)), s  # legacy flat list


def fig_trajectories(data, depth, phase, source):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURFACE)
    plotted = False
    for ax, (key, title, subtitle) in zip(axes.flat, PANELS):
        style(ax, title=title, xlabel="pass index k", ylabel=None)
        ax.text(0.0, 1.14, subtitle, transform=ax.transAxes, color=INK_2, fontsize=7.5)
        for mode, label, color in MODES:
            xs, ys = series_of(data, mode, depth, phase, key)
            if not xs:
                continue
            plotted = True
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, zorder=3)
            ax.annotate(label, (xs[-1], ys[-1]), textcoords="offset points", xytext=(5, 0),
                        color=color, fontsize=8, va="center", fontweight="medium")
        if key.startswith("cos"):
            ax.axhline(0.0, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.margins(x=0.14)
    if not plotted:
        plt.close(fig)
        return None
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9,
               labelcolor=INK_2, ncol=2, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(
        f"Inkling-2-Mini recurrent core: per-pass trajectory at p={depth} ({phase} forward)",
        color=INK, fontsize=12, x=0.01, ha="left", y=0.985,
    )
    fig.text(0.01, 0.005, f"source: {source} | core layers 6-17 | trained depth p=3",
             color=INK_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    out = FIGS / f"fig1_trajectory_p{depth}_{phase}.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def fig_accuracy(data, passes, source, n_items):
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    style(ax, title="Multi-hop accuracy vs loop depth", xlabel="passes through the recurrent core",
          ylabel="accuracy")
    one_item = 1.0 / n_items
    base = data["naive"].get("3", {}).get("acc")
    if base is not None:
        ax.axhspan(base - one_item, base + one_item, color=GRID, zorder=0)
        ax.text(passes[-1], base + one_item, f"  +/-1 item ({one_item:.3f}) around the p=3 default",
                color=INK_2, fontsize=7.5, va="bottom", ha="right")
    for mode, label, color in MODES:
        xs = [p for p in passes if str(p) in data[mode]]
        ys = [data[mode][str(p)]["acc"] for p in xs]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, zorder=3)
        ax.annotate(label, (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0),
                    color=color, fontsize=9, va="center", fontweight="medium")
    ax.axvline(3, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    ax.text(3, ax.get_ylim()[1], " trained depth", color=INK_2, fontsize=8, va="top")
    ax.set_xticks(passes)
    ax.set_ylim(bottom=0)
    ax.margins(x=0.1)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2)
    fig.text(0.01, 0.01, f"source: {source} | {n_items} items, greedy, no chain-of-thought",
             color=INK_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = FIGS / "fig2_accuracy_vs_depth.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def fig_stability(data, passes, source, phase="decode"):
    specs = [
        (f"{phase}_rms_growth", "norm growth: RMS(last pass) / RMS(pass 1)", 1.0),
        (f"{phase}_oscillating_pass_frac", "fraction of passes that undid the previous update", 0.0),
        (f"{phase}_mean_effective_passes", "mean effective passes per token", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), facecolor=SURFACE)
    for ax, (key, title, ref) in zip(axes, specs):
        style(ax, title=title, xlabel="loop depth p")
        if ref is not None:
            ax.axhline(ref, color=INK_2, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        for mode, label, color in MODES:
            xs, ys = [], []
            for p in passes:
                st = (data[mode].get(str(p)) or {}).get("norm_stats") or {}
                if st.get(key) is not None:
                    xs.append(p)
                    ys.append(st[key])
            if not xs:
                continue
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=label, zorder=3)
            ax.annotate(label, (xs[-1], ys[-1]), textcoords="offset points", xytext=(5, 0),
                        color=color, fontsize=8, va="center", fontweight="medium")
        ax.set_xticks(passes)
        ax.margins(x=0.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9,
               labelcolor=INK_2, ncol=2, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(f"Late-pass stability vs loop depth ({phase} forward)", color=INK, fontsize=12,
                 x=0.01, ha="left", y=0.985)
    fig.text(0.01, 0.01, f"source: {source}", color=INK_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    out = FIGS / f"fig3_stability_vs_depth_{phase}.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    data, source, passes = load()
    n_items = data.get("n_items", 32)
    written = []
    for depth in (p for p in (16, 24) if str(p) in data["naive"]):
        for phase in ("decode", "prefill"):
            out = fig_trajectories(data, depth, phase, source)
            if out:
                written.append(out)
    written.append(fig_accuracy(data, passes, source, n_items))
    for phase in ("decode", "prefill"):
        written.append(fig_stability(data, passes, source, phase))
    for w in written:
        print("wrote", w.relative_to(HERE.parent.parent) if w else w)


if __name__ == "__main__":
    main()
