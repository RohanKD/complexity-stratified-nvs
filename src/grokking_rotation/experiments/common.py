"""Shared helpers for experiment scripts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from grokking_rotation.data.coil import build_coil_manifest
from grokking_rotation.data.splits import build_pair_manifest_coil
from grokking_rotation.data.paired_view_dataset import PairedViewDataset
from grokking_rotation.experiments.complexity import assign_quartiles


IMG_H = IMG_W = 64

_TRAIN_TFM = T.Compose([
    T.RandomHorizontalFlip(),
    T.Resize((IMG_H, IMG_W)),
    T.ToTensor(),
])
_EVAL_TFM = T.Compose([
    T.Resize((IMG_H, IMG_W)),
    T.ToTensor(),
])

_CACHED_MANIFEST: dict[str, pd.DataFrame] = {}


def _get_manifest(coil_dir: Path) -> pd.DataFrame:
    key = str(coil_dir)
    if key not in _CACHED_MANIFEST:
        df, _ = build_coil_manifest(coil_dir, out_dir=coil_dir.parent, allow_partial=True,
                                    compute_hashes=False)
        _CACHED_MANIFEST[key] = df
    return _CACHED_MANIFEST[key]


def make_quartile_fn(complexity_df: pd.DataFrame,
                     col: str = "complexity"):
    """Return a function mapping obj_id (int) → 'Q1'/'Q2'/'Q3'/'Q4'."""
    df = assign_quartiles(complexity_df, col)
    mapping = dict(zip(df["obj_id"], df["quartile"]))

    def _fn(obj_id: int) -> str:
        return mapping.get(obj_id, "Q2")

    return _fn


def make_loaders(
    coil_dir: Path,
    train_ids: list[int],
    test_ids: list[int],
    delta_deg: int = 90,
    batch_size: int = 64,
    num_workers: int = 4,
    train_length: int | None = None,
    eval_n_samples: int = 320,
) -> tuple[DataLoader, DataLoader]:
    """Build (train_loader, test_loader) for a COIL-100 experiment."""
    view_mf = _get_manifest(coil_dir)

    train_pairs = build_pair_manifest_coil(view_mf, train_ids, delta_deg=delta_deg)
    test_pairs  = build_pair_manifest_coil(view_mf, test_ids,  delta_deg=delta_deg)

    if train_length is not None and len(train_pairs) < train_length:
        train_pairs = train_pairs.sample(
            n=train_length, replace=True, random_state=42
        ).reset_index(drop=True)

    if eval_n_samples < len(test_pairs):
        test_pairs = test_pairs.sample(
            n=eval_n_samples, replace=False, random_state=42
        ).reset_index(drop=True)

    train_ds = PairedViewDataset(train_pairs, image_size=IMG_H, train=True)
    test_ds  = PairedViewDataset(test_pairs,  image_size=IMG_H, train=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader
