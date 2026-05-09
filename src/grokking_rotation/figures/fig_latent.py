"""Figures for VAE latent-space diagnostics."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_circle_score_curve(
    circle_scores_df: pd.DataFrame,
    fig_path: Path,
    dpi: int = 180,
) -> None:
    """Line plot of PCA circle score vs training steps.

    Args:
        circle_scores_df: DataFrame with columns step, circle_score.
        fig_path:         Output path.
    """
    steps  = circle_scores_df["step"] / 1000
    scores = circle_scores_df["circle_score"]

    fig, ax = plt.subplots(figsize=(4.2, 2.8))

    ax.plot(steps, scores, color="#5B4EA8", lw=2.2, marker="o", ms=5, zorder=3)
    ax.fill_between(steps, scores.min() - 0.02, scores, alpha=0.12, color="#5B4EA8")

    ax.axhspan(0.95, 1.01, alpha=0.06, color="#2CA02C", zorder=1)
    ax.text(steps.max() * 0.6, 0.952, "stable ≥ 0.96", fontsize=7,
            color="#2CA02C", va="bottom")

    ax.set_xlim(steps.min(), steps.max())
    ax.set_ylim(max(0.0, scores.min() - 0.04), min(1.02, scores.max() + 0.02))
    ax.set_xlabel("Training steps (×10³)", fontsize=9)
    ax.set_ylabel("Circle score", fontsize=9)
    ax.set_title("$z_\\mathrm{rot}$ circular manifold formation", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved → {fig_path}")


def plot_latent_circles(
    latent_snapshots: list[dict],
    fig_path: Path,
    dpi: int = 150,
) -> None:
    """Grid of PCA projections of z_rot at multiple training checkpoints.

    Each snapshot in latent_snapshots is a dict with:
        step:          int
        z_rots:        (72, D) ndarray
        circle_score:  float
    """
    from sklearn.decomposition import PCA

    n     = len(latent_snapshots)
    ncols = min(n, 5)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(2.8 * ncols, 2.8 * nrows))
    axes = np.array(axes).reshape(-1)
    angles = np.linspace(0, 360, 72, endpoint=False)

    for i, snap in enumerate(latent_snapshots):
        ax = axes[i]
        z  = snap["z_rots"]
        z2 = PCA(n_components=2).fit_transform(z)
        cs = snap["circle_score"]
        ax.scatter(z2[:, 0], z2[:, 1], c=angles, cmap="hsv",
                   s=20, vmin=0, vmax=360)
        ax.set_title(f"step {snap['step']//1000}k\ncircle={cs:.2f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle("$z_{\\rm rot}$ PCA projection across training (hue = Δθ)",
                 fontsize=9)
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved → {fig_path}")
