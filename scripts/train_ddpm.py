"""Train the conditional DDPM for a single (N, seed) configuration.

Example:
    python scripts/train_ddpm.py \\
        --coil-dir /home/rohan/perspective/coil-100/coil-100 \\
        --complexity-csv /home/rohan/perspective/results/complexity_scores.csv \\
        --n-train 40 --seed 42 --steps 30000 \\
        --ckpt-dir checkpoints --result-dir results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from grokking_rotation.utils.seed import set_seed
from grokking_rotation.data.splits import train_test_split
from grokking_rotation.experiments.common import make_loaders, make_quartile_fn
from grokking_rotation.training.ddpm_trainer import train_ddpm
from grokking_rotation.figures.fig_grokking import plot_single_seed_dynamics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--coil-dir",      type=Path, required=True)
    p.add_argument("--complexity-csv", type=Path, required=True)
    p.add_argument("--n-train",  type=int, default=40)
    p.add_argument("--n-test",   type=int, default=20)
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--steps",    type=int, default=30_000)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--batch",    type=int, default=64)
    p.add_argument("--lr",       type=float, default=2e-4)
    p.add_argument("--shuffle-delta", action="store_true")
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--result-dir", type=Path, default=Path("results"))
    p.add_argument("--fig-dir",  type=Path, default=Path("figures"))
    p.add_argument("--device",   default="cuda")
    p.add_argument("--tag",      default="")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cx = pd.read_csv(args.complexity_csv)
    quartile_fn = make_quartile_fn(cx)
    train_ids, test_ids = train_test_split(args.n_train, args.n_test, args.seed)
    print(f"N_train={len(train_ids)}  N_test={len(test_ids)}")

    train_loader, test_loader = make_loaders(
        args.coil_dir, train_ids, test_ids, batch_size=args.batch
    )

    tag = args.tag or f"ddpm_N{args.n_train}_s{args.seed}"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    model, log = train_ddpm(
        train_loader, test_loader, quartile_fn, device,
        total_steps=args.steps,
        eval_every=args.eval_every,
        tag=tag,
        ckpt_dir=args.ckpt_dir,
        shuffle_delta=args.shuffle_delta,
        lr=args.lr,
    )

    csv_path = args.result_dir / f"{tag}.csv"
    log.to_csv(csv_path, index=False)
    print(f"Log saved → {csv_path}")

    if len(log):
        plot_single_seed_dynamics(log, args.fig_dir / f"{tag}_dynamics.png")

    if len(log):
        last = log.iloc[-1]
        print(f"\nFinal: Q1={last.get('vgg_q1', float('nan')):.3f}  "
              f"Q4={last.get('vgg_q4', float('nan')):.3f}  "
              f"loss={last.get('train_loss', float('nan')):.4f}")


if __name__ == "__main__":
    main()
