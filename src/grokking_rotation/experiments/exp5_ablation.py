"""Experiment 5: Δθ ablation — normal vs shuffled rotation conditioning."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from grokking_rotation.data.splits import train_test_split
from grokking_rotation.experiments.common import make_loaders, make_quartile_fn
from grokking_rotation.training.ddpm_trainer import train_ddpm, evaluate_ddpm


def run(
    coil_dir: Path,
    complexity_df: pd.DataFrame,
    device: torch.device,
    result_dir: Path,
    total_steps: int = 15_000,
    N: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Train two models (normal vs shuffled delta) and compare."""
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "exp5_ablation.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    quartile_fn = make_quartile_fn(complexity_df)
    train_ids, test_ids = train_test_split(N, n_test=20, seed=seed)
    train_loader, test_loader = make_loaders(coil_dir, train_ids, test_ids)

    rows = []
    for condition, shuffle in [("normal", False), ("shuffled", True)]:
        tag = f"exp5_{condition}_N{N}_s{seed}"
        model, log = train_ddpm(
            train_loader, test_loader, quartile_fn, device,
            total_steps=total_steps, eval_every=total_steps,
            tag=tag, shuffle_delta=shuffle,
        )
        if len(log):
            last = log.iloc[-1]
            rows.append({
                "condition": condition,
                "vgg_q1":    last.get("vgg_q1", float("nan")),
                "vgg_q4":    last.get("vgg_q4", float("nan")),
            })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df
