"""DDPM training loop for the conditional U-Net."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import re as _re

from grokking_rotation.models.diffusion import p_losses, ddim_sample


def _uid_to_int(uid: str) -> int:
    """Extract integer obj_id from uid like 'COIL_obj_021' → 21."""
    m = _re.search(r"(\d+)$", str(uid))
    return int(m.group(1)) if m else 0
from grokking_rotation.models.unet import ConditionalUNet
from grokking_rotation.metrics.perceptual import vgg_cosine_dist
from grokking_rotation.training.checkpointing import save_checkpoint


_DEFAULT_LR    = 2e-4
_DEFAULT_BATCH = 64
_IMG_H = _IMG_W = 64


@torch.no_grad()
def evaluate_ddpm(
    model: ConditionalUNet,
    test_loader: DataLoader,
    quartile_fn: Callable[[int], str],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate VGG cosine distance per complexity quartile on a held-out loader."""
    model.eval()
    results: dict[str, list[float]] = {"Q1": [], "Q2": [], "Q3": [], "Q4": []}

    for batch in test_loader:
        src = batch["source_image"].to(device)
        tgt = batch["target_image"].to(device)
        dt  = batch["delta_rad"].to(device)
        pred = ddim_sample(model, src, dt, device, img_h=_IMG_H, img_w=_IMG_W)
        for i, uid in enumerate(batch["object_uid"]):
            oid = _uid_to_int(uid)
            d = vgg_cosine_dist(pred[i:i+1], tgt[i:i+1], device)
            results[quartile_fn(oid)].append(d)

    model.train()
    return {q: float(np.mean(v)) if v else float("nan") for q, v in results.items()}


def train_ddpm(
    train_loader: DataLoader,
    test_loader: DataLoader,
    quartile_fn: Callable[[int], str],
    device: torch.device,
    total_steps: int = 30_000,
    eval_every:  int = 1_000,
    tag: str = "ddpm",
    ckpt_dir: Path | None = None,
    save_every: int = 10_000,
    shuffle_delta: bool = False,
    lr: float = _DEFAULT_LR,
) -> tuple[ConditionalUNet, pd.DataFrame]:
    """Train a ConditionalUNet and return (model, log_dataframe).

    Args:
        train_loader:   DataLoader yielding batches with keys source/target/delta_theta/object_id.
        test_loader:    Held-out DataLoader for periodic evaluation.
        quartile_fn:    Maps object_id → 'Q1'/'Q2'/'Q3'/'Q4'.
        device:         Training device.
        total_steps:    Total gradient steps.
        eval_every:     Steps between held-out evaluations.
        tag:            Run identifier (used for checkpoint filenames and tqdm label).
        ckpt_dir:       Directory to save checkpoints.  None = no saving.
        save_every:     Steps between checkpoint saves (only if ckpt_dir is set).
        shuffle_delta:  If True, randomly permute delta_theta within each batch
                        (ablation: breaks rotation conditioning signal).
        lr:             Peak learning rate.

    Returns:
        Trained model and a DataFrame with one row per evaluation step.
    """
    model = ConditionalUNet().to(device)
    opt   = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    log:          list[dict] = []
    train_losses: list[float] = []
    step = 0
    pbar = tqdm(total=total_steps, desc=tag, dynamic_ncols=True)

    loader_it: Iterator = iter(train_loader)

    def _next_batch():
        nonlocal loader_it
        try:
            return next(loader_it)
        except StopIteration:
            loader_it = iter(train_loader)
            return next(loader_it)

    while step < total_steps:
        batch = _next_batch()
        src = batch["source_image"].to(device)
        tgt = batch["target_image"].to(device)
        dt  = batch["delta_rad"].to(device)

        if shuffle_delta:
            dt = dt[torch.randperm(dt.shape[0], device=device)]

        loss = p_losses(model, tgt, src, dt, device)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        train_losses.append(loss.item())
        step += 1
        pbar.update(1)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

        if step % eval_every == 0:
            avg_loss = float(np.mean(train_losses[-eval_every:]))
            scores   = evaluate_ddpm(model, test_loader, quartile_fn, device)
            row = {"step": step, "train_loss": avg_loss,
                   **{f"vgg_{k.lower()}": v for k, v in scores.items()}}
            log.append(row)
            tqdm.write(
                f"[{tag}] step={step:5d}  loss={avg_loss:.4f}  "
                f"Q1={scores['Q1']:.3f}  Q4={scores['Q4']:.3f}"
            )

        if ckpt_dir is not None and step % save_every == 0:
            save_checkpoint(
                ckpt_dir / f"{tag}_step{step:06d}.pt",
                model, opt, step,
                metadata={"tag": tag, "step": step},
            )

    pbar.close()

    if ckpt_dir is not None:
        save_checkpoint(
            ckpt_dir / f"{tag}_final.pt", model, opt, step,
            metadata={"tag": tag, "step": step},
        )

    return model, pd.DataFrame(log)
