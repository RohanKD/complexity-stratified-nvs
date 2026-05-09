"""Manifest loading, saving, and filtering utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from grokking_rotation.utils.io import load_manifest, save_dataframe
from grokking_rotation.data.schemas import validate_view_manifest, validate_pair_manifest


def load_view_manifest(path: str | Path, validate: bool = True) -> pd.DataFrame:
    """Load view manifest and optionally validate schema."""
    df = load_manifest(path)
    if validate:
        errors = validate_view_manifest(df)
        if errors:
            raise ValueError(f"View manifest validation failed:\n" + "\n".join(errors))
    return df


def load_pair_manifest(path: str | Path, validate: bool = True) -> pd.DataFrame:
    """Load pair manifest and optionally validate schema."""
    df = load_manifest(path)
    if validate:
        errors = validate_pair_manifest(df)
        if errors:
            raise ValueError(f"Pair manifest validation failed:\n" + "\n".join(errors))
    return df


def filter_by_split(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Filter manifest to rows with the given split."""
    if "split" not in df.columns:
        raise ValueError("Manifest does not have a 'split' column")
    return df[df["split"] == split].reset_index(drop=True)


def filter_by_objects(df: pd.DataFrame, object_uids: list[str]) -> pd.DataFrame:
    """Filter manifest to rows for the given object UIDs."""
    return df[df["object_uid"].isin(object_uids)].reset_index(drop=True)


def get_object_uids(df: pd.DataFrame) -> list[str]:
    """Return sorted unique object UIDs from a manifest."""
    return sorted(df["object_uid"].unique().tolist())


def save_view_manifest(df: pd.DataFrame, out_dir: str | Path) -> dict:
    """Save view manifest as parquet + csv."""
    return save_dataframe(df, out_dir, "manifest")


def save_pair_manifest(df: pd.DataFrame, out_dir: str | Path, stem: str = "pair_manifest") -> dict:
    """Save pair manifest as parquet + csv."""
    return save_dataframe(df, out_dir, stem)
