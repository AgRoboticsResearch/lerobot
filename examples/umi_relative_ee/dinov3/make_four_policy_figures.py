#!/usr/bin/env python
"""Four-policy open-loop comparison figures (all at 500k steps).

Reads the four *_open_loop_metrics.json files under outputs/dinov3_training/eval/
and writes PNGs into outputs/dinov3_training/eval/figures/.
Style follows examples/umi_relative_ee/make_report_figures.py: light surface,
recessive grid, no dual axes, direct labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL_DIR = Path("outputs/dinov3_training/eval")
FIGDIR = EVAL_DIR / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

RUNS = [
    ("Original ACT", "original_act_1459_500k", "#2a78d6"),
    ("π0.5 split-LoRA", "pi05_1459_500k", "#1baf7a"),
    ("dino-act", "act_dinov3_l1_seed1000_500000steps_from100k", "#eb6834"),
    ("dino-flow", "dino_flow_seed1000_500000steps_from100k", "#4a3aa7"),
    ("CoRP", "corp_seed1000_500000steps", "#008300"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 1.0, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
})


def load():
    rows = []
    for label, run, color in RUNS:
        p = next((EVAL_DIR / run).glob("*_open_loop_metrics.json"))
        d = json.loads(p.read_text())
        s = d["summary"]
        assert s["num_episodes"] == 100 and s["num_samples"] == 1000, (run, s)
        eb = s["episode_balanced"]
        rows.append({
            "label": label, "color": color,
            "xyz_end_cm": eb["xyz_end_m"] * 100,
            "rot_end_deg": eb["rotation_end_deg"],
            "xyz_mean_cm": eb["xyz_chunk_mean_m"] * 100,
            "rot_jerk": eb["rot_jerk_deg"],
            "grip_end": eb["gripper_end"],
            "latency_ms": d["inference_latency_seconds"]["mean_seconds"] * 1000,
        })
    return rows


def fig1_bars(rows):
    panels = [
        ("xyz_end_cm", "XYZ endpoint error (cm)", "{:.2f}"),
        ("rot_end_deg", "Rotation endpoint error (deg)", "{:.2f}"),
        ("xyz_mean_cm", "XYZ chunk-mean error (cm)", "{:.2f}"),
        ("rot_jerk", "Rotation 2nd-difference (deg)", "{:.3f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    for ax, (key, title, fmt) in zip(axes.flat, panels):
        vals = [r[key] for r in rows]
        bars = ax.bar([r["label"] for r in rows], vals,
                      color=[r["color"] for r in rows], width=0.62)
        ax.set_title(title, fontsize=11, color=INK)
        ax.grid(axis="y", zorder=0)
        for b in bars:
            b.set_zorder(3)
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=9, color=INK2,
                        xytext=(0, 2), textcoords="offset points")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.tick_params(axis="x", labelsize=9)
        plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    fig.suptitle("Open-loop validation, 100 episodes × 10 queries, all policies at 500k steps",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGDIR / "fig1_four_policy_metrics.png", dpi=170)
    plt.close(fig)


def fig2_accuracy_vs_smoothness(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.grid(zorder=0)
    for r in rows:
        ax.scatter(r["rot_jerk"], r["xyz_end_cm"], s=140, color=r["color"],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.annotate(r["label"], (r["rot_jerk"], r["xyz_end_cm"]),
                    xytext=(8, 6), textcoords="offset points",
                    fontsize=10, color=INK)
    ax.set_xlabel("Rotation 2nd-difference (deg) — lower is smoother")
    ax.set_ylabel("XYZ endpoint error (cm) — lower is better")
    ax.set_title("Accuracy vs smoothness (bottom-left is best)", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_accuracy_vs_smoothness.png", dpi=170)
    plt.close(fig)


def fig3_latency_vs_accuracy(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
    for ax, key, ylabel in [
        (axes[0], "xyz_end_cm", "XYZ endpoint error (cm)"),
        (axes[1], "rot_end_deg", "Rotation endpoint error (deg)"),
    ]:
        ax.grid(zorder=0)
        for r in rows:
            ax.scatter(r["latency_ms"], r[key], s=140, color=r["color"],
                       edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.annotate(r["label"], (r["latency_ms"], r[key]),
                        xytext=(8, 6), textcoords="offset points",
                        fontsize=10, color=INK)
        ax.set_xscale("log")
        ax.set_xlabel("Mean inference latency (ms, log scale)")
        ax.set_ylabel(ylabel)
    axes[0].set_title("Latency vs position accuracy", fontsize=12, color=INK)
    axes[1].set_title("Latency vs rotation accuracy", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_latency_vs_accuracy.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    rows = load()
    fig1_bars(rows)
    fig2_accuracy_vs_smoothness(rows)
    fig3_latency_vs_accuracy(rows)
    print("wrote", *(str(p) for p in sorted(FIGDIR.glob("fig*.png"))), sep="\n  ")
