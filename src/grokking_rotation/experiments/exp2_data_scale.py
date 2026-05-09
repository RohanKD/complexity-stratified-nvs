"""Experiment 2: Data scale × complexity sweep."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from grokking_rotation.data.splits import fixed_test_objects, train_test_split
from grokking_rotation.experiments.common import make_loaders, make_quartile_fn
from grokking_rotation.training.ddpm_trainer import train_ddpm


def run(
    coil_dir: Path,
    complexity_df: pd.DataFrame,
    device: torch.device,
    result_dir: Path,
    ckpt_dir: Path,
    Ns: list[int] | None = None,
    seeds: list[int] | None = None,
    total_steps: int = 15_000,
    eval_every: int = 5_000,
) -> pd.DataFrame:
    """Sweep N ∈ Ns over seeds, 15k steps each.

    Returns DataFrame with columns: N, seed, vgg_q1, vgg_q4, train_loss.
    """
    if Ns is None:
        Ns = [10, 20, 40, 60, 80]
    if seeds is None:
        seeds = [42, 7, 123]

    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path = result_dir / "exp2_data_scale.csv"

    done: set[tuple[int, int]] = set()
    if csv_path.exists():
        df_done = pd.read_csv(csv_path)
        done = set(zip(df_done["N"].tolist(), df_done["seed"].tolist()))

    quartile_fn = make_quartile_fn(complexity_df)
    test_ids    = fixed_test_objects(n_test=20, seed=42)
    rows: list[dict] = []

    for N in Ns:
        for seed in seeds:
            if (N, seed) in done:
                continue

            train_ids, _ = train_test_split(N, n_test=20, seed=seed)
            train_loader, test_loader = make_loaders(
                coil_dir, train_ids, test_ids, batch_size=64
            )

            tag = f"exp2_N{N}_s{seed}"
            _, log = train_ddpm(
                train_loader, test_loader, quartile_fn, device,
                total_steps=total_steps, eval_every=eval_every,
                tag=tag,
            )

            if len(log):
                last = log.iloc[-1]
                row = {
                    "N": N, "seed": seed,
                    "vgg_q1":     last.get("vgg_q1",  float("nan")),
                    "vgg_q4":     last.get("vgg_q4",  float("nan")),
                    "train_loss": last.get("train_loss", float("nan")),
                }
                rows.append(row)
                existing = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
                pd.concat([existing, pd.DataFrame([row])],
                          ignore_index=True).to_csv(csv_path, index=False)

    return pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame(rows)
