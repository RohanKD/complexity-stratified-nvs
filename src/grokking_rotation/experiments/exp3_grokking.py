"""Experiment 3: Grokking dynamics — N=40, 30k steps, log every 1k."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from grokking_rotation.data.splits import train_test_split
from grokking_rotation.experiments.common import make_loaders, make_quartile_fn
from grokking_rotation.training.ddpm_trainer import train_ddpm
from grokking_rotation.training.vae_trainer import train_vae
from grokking_rotation.metrics.geometry import circle_score


def run_ddpm(
    coil_dir: Path,
    complexity_df: pd.DataFrame,
    device: torch.device,
    result_dir: Path,
    ckpt_dir: Path,
    seeds: list[int] | None = None,
    total_steps: int = 30_000,
    eval_every: int = 1_000,
    N: int = 40,
) -> dict[int, pd.DataFrame]:
    """Run grokking dynamics for one or more seeds.

    Returns dict mapping seed → log DataFrame.
    """
    if seeds is None:
        seeds = [42]

    result_dir.mkdir(parents=True, exist_ok=True)
    quartile_fn = make_quartile_fn(complexity_df)
    logs: dict[int, pd.DataFrame] = {}

    for seed in seeds:
        csv_path = result_dir / f"exp3_ddpm_s{seed}.csv"
        if csv_path.exists():
            logs[seed] = pd.read_csv(csv_path)
            continue

        train_ids, test_ids = train_test_split(N, n_test=20, seed=seed)
        train_loader, test_loader = make_loaders(coil_dir, train_ids, test_ids)
        tag = f"exp3_ddpm_N{N}_s{seed}"

        _, log = train_ddpm(
            train_loader, test_loader, quartile_fn, device,
            total_steps=total_steps, eval_every=eval_every,
            tag=tag, ckpt_dir=ckpt_dir, save_every=10_000,
        )
        log.to_csv(csv_path, index=False)
        logs[seed] = log

    return logs


def run_vae(
    coil_dir: Path,
    complexity_df: pd.DataFrame,
    device: torch.device,
    result_dir: Path,
    ckpt_dir: Path,
    total_steps: int = 30_000,
    eval_every: int = 1_000,
    log_latent_every: int = 3_000,
    N: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    """Train VAE for grokking dynamics experiment.

    Returns (log_df, latent_snapshots).
    """
    result_dir.mkdir(parents=True, exist_ok=True)
    csv_path   = result_dir / f"exp3_vae_s{seed}.csv"
    snaps_path = result_dir / f"exp3_vae_s{seed}_circle_scores.csv"

    quartile_fn = make_quartile_fn(complexity_df)
    train_ids, test_ids = train_test_split(N, n_test=20, seed=seed)
    train_loader, test_loader = make_loaders(coil_dir, train_ids, test_ids)
    tag = f"exp3_vae_N{N}_s{seed}"

    _, log, snaps = train_vae(
        train_loader, test_loader, quartile_fn, device,
        total_steps=total_steps, eval_every=eval_every,
        log_latent_every=log_latent_every,
        tag=tag, ckpt_dir=ckpt_dir, save_every=10_000,
    )
    log.to_csv(csv_path, index=False)

    if snaps:
        cs_df = pd.DataFrame([
            {"step": s["step"], "circle_score": s["circle_score"]}
            for s in snaps
        ])
        cs_df.to_csv(snaps_path, index=False)

    return log, snaps
