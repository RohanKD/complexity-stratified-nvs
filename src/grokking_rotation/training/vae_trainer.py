"""VAE training loop."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import re as _re

from grokking_rotation.models.vae import ConditionalVAE, kl_loss


def _uid_to_int(uid: str) -> int:
    m = _re.search(r"(\d+)$", str(uid))
    return int(m.group(1)) if m else 0
from grokking_rotation.metrics.perceptual import vgg_cosine_dist, vgg_cosine_loss
from grokking_rotation.metrics.geometry import circle_score, compute_z_rot_circle
from grokking_rotation.training.checkpointing import save_checkpoint

_DEFAULT_LR       = 2e-4
_BETA_KL          = 1e-3
_LAMBDA_DIS       = 1.0
_LAMBDA_PERC      = 0.1


@torch.no_grad()
def evaluate_vae(
    model: ConditionalVAE,
    test_loader: DataLoader,
    quartile_fn: Callable[[int], str],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    results: dict[str, list[float]] = {"Q1": [], "Q2": [], "Q3": [], "Q4": []}

    for batch in test_loader:
        src  = batch["source_image"].to(device)
        tgt  = batch["target_image"].to(device)
        dt   = batch["delta_rad"].to(device)
        pred = model.reconstruct(src, dt.float())
        for i, uid in enumerate(batch["object_uid"]):
            oid = _uid_to_int(uid)
            d = vgg_cosine_dist(pred[i:i+1], tgt[i:i+1], device)
            results[quartile_fn(oid)].append(d)

    model.train()
    return {q: float(np.mean(v)) if v else float("nan") for q, v in results.items()}


@torch.no_grad()
def evaluate_id_consistency(
    model: ConditionalVAE,
    test_loader: DataLoader,
    device: torch.device,
    max_objects: int = 20,
) -> float:
    """Mean std of z_id across views of the same object (lower = more view-invariant)."""
    model.eval()
    from collections import defaultdict
    oid_to_mus: dict[int, list] = defaultdict(list)

    for batch in test_loader:
        src  = batch["source_image"].to(device)
        oids = [_uid_to_int(u) for u in batch["object_uid"]]
        mu, _ = model.encoder(src)
        for i, oid in enumerate(oids):
            if len(oid_to_mus) < max_objects or oid in oid_to_mus:
                oid_to_mus[oid].append(mu[i].cpu().float().numpy())

    stds = []
    for mus in oid_to_mus.values():
        if len(mus) > 1:
            stds.append(np.stack(mus).std(axis=0).mean())

    model.train()
    return float(np.mean(stds)) if stds else float("nan")


def train_vae(
    train_loader: DataLoader,
    test_loader: DataLoader,
    quartile_fn: Callable[[int], str],
    device: torch.device,
    total_steps: int = 30_000,
    eval_every:  int = 1_000,
    log_latent_every: int = 5_000,
    tag: str = "vae",
    ckpt_dir: Path | None = None,
    save_every: int = 10_000,
    beta_kl: float = _BETA_KL,
    lambda_dis: float = _LAMBDA_DIS,
    lambda_perc: float = _LAMBDA_PERC,
    lr: float = _DEFAULT_LR,
) -> tuple[ConditionalVAE, pd.DataFrame, list[dict]]:
    """Train a ConditionalVAE and return (model, log_df, latent_snapshots).

    latent_snapshots is a list of dicts with keys: step, z_rots, circle_score.
    """
    model = ConditionalVAE().to(device)
    opt   = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    n_params = sum(p.numel() for p in model.parameters())
    tqdm.write(f"ConditionalVAE: {n_params / 1e6:.2f}M params")

    log:              list[dict] = []
    latent_snapshots: list[dict] = []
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
        x_s = batch["source_image"].to(device)
        x_t = batch["target_image"].to(device)
        dt  = batch["delta_rad"].float().to(device)

        x_hat, mu, logvar = model(x_s, dt)

        L_recon = F.mse_loss(x_hat, x_t)
        L_kl    = beta_kl * kl_loss(mu, logvar)

        mu_tgt, _ = model.encoder(x_t)
        L_dis = lambda_dis * (1.0 - F.cosine_similarity(mu, mu_tgt, dim=1).mean())

        L_perc = lambda_perc * vgg_cosine_loss(x_hat, x_t, device)

        loss = L_recon + L_kl + L_dis + L_perc
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        step += 1
        pbar.update(1)
        pbar.set_postfix(
            recon=f"{L_recon.item():.4f}",
            kl=f"{L_kl.item():.4f}",
            dis=f"{L_dis.item():.3f}",
        )

        if step % eval_every == 0:
            scores  = evaluate_vae(model, test_loader, quartile_fn, device)
            id_cons = evaluate_id_consistency(model, test_loader, device)
            row = {
                "step":    step,
                "recon":   L_recon.item(),
                "kl":      L_kl.item(),
                "dis":     L_dis.item(),
                "perc":    L_perc.item(),
                "id_cons": id_cons,
                **{f"vgg_{k.lower()}": v for k, v in scores.items()},
            }
            log.append(row)
            tqdm.write(
                f"[{tag}] step={step:5d}  recon={L_recon.item():.4f} "
                f"Q1={scores['Q1']:.3f}  Q4={scores['Q4']:.3f} "
                f"id_cons={id_cons:.4f}"
            )

        if step % log_latent_every == 0:
            z_rots = compute_z_rot_circle(model.rot_emb, device)
            cs     = circle_score(z_rots)
            latent_snapshots.append({"step": step, "z_rots": z_rots,
                                     "circle_score": cs})
            tqdm.write(f"  [latent] step={step}  circle_score={cs:.3f}")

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

    return model, pd.DataFrame(log), latent_snapshots
