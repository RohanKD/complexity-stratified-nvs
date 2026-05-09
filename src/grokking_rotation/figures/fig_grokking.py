"""Figure 2: Grokking dynamics — train loss + Q1/Q4 perceptual distance."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_grokking_dynamics(
    logs: dict[int, pd.DataFrame],
    fig_path: Path,
    metric_q1: str = "vgg_q1",
    metric_q4: str = "vgg_q4",
    dpi: int = 180,
) -> None:
    """Overlay grokking curves for multiple seeds.

    Args:
        logs:      dict mapping seed → log DataFrame (columns: step, train_loss,
                   vgg_q1, vgg_q4).
        fig_path:  Output path.
        dpi:       Output DPI.
    """
    palette = {42: "#2166AC", 7: "#D6604D", 123: "#4DAC26"}
    fallback_colors = ["#9B59B6", "#E67E22", "#1ABC9C"]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))

    for i, (seed, log) in enumerate(sorted(logs.items())):
        steps = log["step"] / 1000
        color = palette.get(seed, fallback_colors[i % len(fallback_colors)])
        label = f"seed {seed}"
        axes[0].plot(steps, log[metric_q1], color=color, lw=1.5, label=label)
        axes[1].plot(steps, log[metric_q4], color=color, lw=1.5, label=label)

    for ax, title in zip(axes, ["Q1 — simple objects", "Q4 — complex objects"]):
        ax.set_xlabel("Steps (×10³)", fontsize=8)
        ax.set_ylabel("VGG cosine dist ↓", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Grokking dynamics across seeds (N=40, DDPM)", fontsize=9)
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved → {fig_path}")


def plot_single_seed_dynamics(
    log: pd.DataFrame,
    fig_path: Path,
    metric_q1: str = "vgg_q1",
    metric_q4: str = "vgg_q4",
    dpi: int = 180,
) -> None:
    """Train loss + Q1/Q4 on dual axes for a single seed."""
    fig, ax1 = plt.subplots(figsize=(4.5, 3))
    ax2 = ax1.twinx()

    steps = log["step"] / 1000
    ax1.plot(steps, log["train_loss"], color="#888", lw=1.2, label="Train loss")
    ax1.set_ylabel("Training loss (MSE)", color="#666", fontsize=8)
    ax1.tick_params(axis="y", labelcolor="#666")
    ax1.set_ylim(bottom=0)

    ax2.plot(steps, log[metric_q1], color="#2166AC", lw=1.5, label="Q1 (simple)")
    ax2.plot(steps, log[metric_q4], color="#D6604D", lw=1.5, ls="--", label="Q4 (complex)")
    ax2.set_ylabel("VGG cosine dist ↓", fontsize=8)

    ax1.set_xlabel("Training steps (×10³)", fontsize=8)
    lines = ax1.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=7)
    ax1.set_title("Grokking dynamics (N=40, DDPM)", fontsize=9)
    ax1.spines["top"].set_visible(False)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved → {fig_path}")
