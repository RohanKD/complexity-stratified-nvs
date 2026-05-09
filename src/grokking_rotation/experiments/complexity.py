"""Experiment 1: Compute view-complexity scores for all COIL-100 objects."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from grokking_rotation.metrics.geometry import view_complexity


def compute_complexity_scores(
    coil_dir: Path,
    device: torch.device,
    delta_deg: int = 90,
    img_size: int = 64,
    n_objects: int = 100,
) -> pd.DataFrame:
    """Compute C(o; delta_deg) for all objects.

    Returns DataFrame with columns: obj_id, complexity.
    """
    rows = []
    for obj_id in tqdm(range(1, n_objects + 1), desc="complexity"):
        try:
            c = view_complexity(obj_id, coil_dir, device,
                                delta_deg=delta_deg, img_size=img_size)
            rows.append({"obj_id": obj_id, "complexity": c})
        except FileNotFoundError:
            pass
    return pd.DataFrame(rows)


def assign_quartiles(df: pd.DataFrame,
                     col: str = "complexity") -> pd.DataFrame:
    """Add a 'quartile' column (Q1/Q2/Q3/Q4) to a complexity DataFrame."""
    q1 = df[col].quantile(0.25)
    q2 = df[col].quantile(0.50)
    q3 = df[col].quantile(0.75)

    def _cat(v: float) -> str:
        if v <= q1:   return "Q1"
        if v <= q2:   return "Q2"
        if v <= q3:   return "Q3"
        return "Q4"

    df = df.copy()
    df["quartile"] = df[col].map(_cat)
    return df
