"""Figure 3: Data scale × complexity sweep."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_data_scale(
    df: pd.DataFrame,
    fig_path: Path,
    q1_col: str = "vgg_q1",
    q4_col: str = "vgg_q4",
    dpi: int = 180,
) -> None:
    """Line plot with shaded ±1σ bands, one line per quartile.

    Args:
        df:       DataFrame with columns N, seed, vgg_q1, vgg_q4.
        fig_path: Output path.
        dpi:      Output DPI.
    """
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.yaxis.grid(True, color="#EEEEEE")
    ax.set_axisbelow(True)

    for col, label, color, marker in [
        (q1_col, "Simple (Q1)", "#2166AC", "o"),
        (q4_col, "Complex (Q4)", "#D6604D", "s"),
    ]:
        if col not in df.columns:
            continue
        grp = df.groupby("N")[col]
        m   = grp.mean()
        s   = grp.std().fillna(0)
        ax.fill_between(m.index, m - s, m + s, alpha=0.15, color=color)
        ax.plot(m.index, m, f"{marker}-", color=color, lw=1.5, label=label)

    Ns = sorted(df["N"].unique())
    ax.set_xticks(Ns)
    ax.set_xlabel("Training objects (N)", fontsize=9)
    ax.set_ylabel("VGG cosine dist ↓", fontsize=9)
    ax.set_title("Data scale × complexity", fontsize=9)
    ax.legend(framealpha=0.9, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved → {fig_path}")
