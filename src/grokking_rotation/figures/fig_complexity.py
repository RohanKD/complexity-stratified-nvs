"""Figure 1: COIL-100 quartile examples (4 objects × 4 angles)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms as T


def plot_complexity_quartiles(
    coil_dir: Path,
    fig_path: Path,
    objects: list[tuple[str, int, float]] | None = None,
    angles: list[int] | None = None,
    img_size: int = 64,
    dpi: int = 180,
) -> None:
    """4-row × 4-column figure: one row per quartile, one column per angle.

    Args:
        coil_dir:  COIL-100 directory.
        fig_path:  Output path (.png).
        objects:   List of (quartile_label, obj_id, complexity) in Q1→Q4 order.
                   Defaults to the paper's canonical choices.
        angles:    List of 4 angles in degrees.  Default [0, 90, 180, 270].
        dpi:       Output DPI.
    """
    if objects is None:
        objects = [
            ("Q1", 95, 0.021),
            ("Q2", 36, 0.289),
            ("Q3", 54, 0.434),
            ("Q4", 21, 0.629),
        ]
    if angles is None:
        angles = [0, 90, 180, 270]

    tfm = T.Compose([T.Resize((img_size, img_size))])

    n_rows = len(objects)
    n_cols = len(angles)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 1.1, n_rows * 1.2),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.08})
    fig.patch.set_facecolor("white")

    for r, (qlabel, obj_id, score) in enumerate(objects):
        for c, ang in enumerate(angles):
            ax = axes[r, c]
            p  = coil_dir / f"obj{obj_id}__{ang}.png"
            img = tfm(Image.open(p).convert("RGB"))
            ax.imshow(np.array(img))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_edgecolor("#bbb")
            if c == 0:
                ax.set_ylabel(f"{qlabel} · obj{obj_id}\n$C={score:.3f}$",
                              fontsize=7, rotation=0, ha="right", va="center",
                              labelpad=4)
        axes[r, -1].spines["right"].set_visible(False)

    for c, ang in enumerate(angles):
        axes[0, c].set_title(f"{ang}°", fontsize=8, pad=3)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {fig_path}")
