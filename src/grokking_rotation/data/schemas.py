"""Canonical manifest schemas as dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import pandas as pd


# Required columns for the view manifest
VIEW_MANIFEST_COLUMNS = [
    "dataset",
    "object_id",
    "object_uid",
    "category",
    "product_id",
    "view_id",
    "view_index",
    "azimuth_deg",
    "elevation_deg",
    "camera_id",
    "image_path",
    "mask_path",
    "depth_path",
    "normal_path",
    "split",
    "width",
    "height",
    "sha256",
    "valid",
    "notes",
]

# Required columns for the pair manifest
PAIR_MANIFEST_COLUMNS = [
    "dataset",
    "object_uid",
    "category",
    "split",
    "source_view_id",
    "target_view_id",
    "source_azimuth_deg",
    "target_azimuth_deg",
    "delta_deg",
    "source_image_path",
    "target_image_path",
    "source_mask_path",
    "target_mask_path",
    "source_depth_path",
    "target_depth_path",
    "source_normal_path",
    "target_normal_path",
    "pair_id",
]


@dataclass
class ViewRecord:
    """One row of the view manifest."""
    dataset: str
    object_id: str
    object_uid: str          # globally unique: e.g. COIL_obj_001
    category: Optional[str]
    product_id: Optional[str]
    view_id: str             # globally unique: e.g. COIL_obj_001_az090
    view_index: int
    azimuth_deg: float
    elevation_deg: Optional[float]
    camera_id: Optional[str]
    image_path: str          # absolute path
    mask_path: Optional[str]
    depth_path: Optional[str]
    normal_path: Optional[str]
    split: Optional[str]
    width: int
    height: int
    sha256: str
    valid: bool
    notes: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PairRecord:
    """One row of the pair manifest."""
    dataset: str
    object_uid: str
    category: Optional[str]
    split: str
    source_view_id: str
    target_view_id: str
    source_azimuth_deg: float
    target_azimuth_deg: float
    delta_deg: float
    source_image_path: str
    target_image_path: str
    source_mask_path: Optional[str]
    target_mask_path: Optional[str]
    source_depth_path: Optional[str]
    target_depth_path: Optional[str]
    source_normal_path: Optional[str]
    target_normal_path: Optional[str]
    pair_id: str             # deterministic hash of (object_uid, source_view_id, target_view_id)

    def to_dict(self) -> dict:
        return asdict(self)


def validate_view_manifest(df: pd.DataFrame) -> list[str]:
    """Return list of error strings; empty means valid."""
    errors = []
    for col in VIEW_MANIFEST_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    if "object_uid" in df.columns and df["object_uid"].duplicated().any():
        # object_uid can repeat (multiple views per object), view_id must be unique
        pass
    if "view_id" in df.columns and df["view_id"].duplicated().any():
        dupes = df[df["view_id"].duplicated()]["view_id"].tolist()
        errors.append(f"Duplicate view_ids: {dupes[:5]}")
    return errors


def validate_pair_manifest(df: pd.DataFrame) -> list[str]:
    """Return list of error strings; empty means valid."""
    errors = []
    for col in PAIR_MANIFEST_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    if "pair_id" in df.columns and df["pair_id"].duplicated().any():
        errors.append("Duplicate pair_ids detected")
    return errors
