"""Plotting utilities with consistent styling."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "q1": "#2166AC",
    "q2": "#74ADD1",
    "q3": "#F4A582",
    "q4": "#D6604D",
    "train": "#555555",
    "test": "#E8735A",
    "copy_source": "#AAAAAA",
    "nn_retrieval": "#E07B39",
    "ddpm": "#4393C3",
    "vae": "#66C2A5",
}

FONT_SIZES = {
    "title": 10,
    "axis_label": 9,
    "tick_label": 8,
    "legend": 8,
    "annotation": 7.5,
}


def apply_default_style() -> None:
    """Apply consistent matplotlib style for paper figures."""
    plt.rcParams.update({
        "font.size": FONT_SIZES["tick_label"],
        "axes.titlesize": FONT_SIZES["title"],
        "axes.labelsize": FONT_SIZES["axis_label"],
        "legend.fontsize": FONT_SIZES["legend"],
        "xtick.labelsize": FONT_SIZES["tick_label"],
        "ytick.labelsize": FONT_SIZES["tick_label"],
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig: plt.Figure, path: str, also_pdf: bool = True) -> None:
    """Save figure as PNG and optionally PDF."""
    import os
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight")
    if also_pdf:
        fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
