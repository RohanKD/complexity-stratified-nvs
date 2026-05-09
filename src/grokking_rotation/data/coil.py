"""COIL-100 dataset parsing.

COIL-100 naming conventions:
  Standard:  obj{n}__{angle}.png   where angle is in {0, 5, 10, ..., 355}
  All images are 128x128 PNG on black background.
  Objects are numbered 1-100.
  72 views per object (every 5 degrees).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image
from tqdm import tqdm

from grokking_rotation.data.schemas import ViewRecord
from grokking_rotation.utils.hash import sha256_file
from grokking_rotation.utils.logging import get_logger

logger = get_logger(__name__)

# COIL-100 expected constants
COIL_N_OBJECTS = 100
COIL_N_VIEWS = 72
COIL_ANGLE_STEP = 5
COIL_ANGLES = list(range(0, 360, COIL_ANGLE_STEP))  # 0, 5, 10, ..., 355

# Pattern: obj{n}__{angle}.png  (two underscores)
_COIL_PATTERN = re.compile(r"^obj(\d+)__(\d+)\.png$", re.IGNORECASE)


def parse_coil_filename(filename: str) -> Optional[tuple[int, int]]:
    """Parse COIL filename. Returns (object_id, angle_deg) or None."""
    m = _COIL_PATTERN.match(Path(filename).name)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def build_coil_manifest(
    raw_root: str | Path,
    out_dir: str | Path,
    image_ext: str = "png",
    allow_partial: bool = False,
    compute_hashes: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Scan raw_root for COIL-100 images and build a view manifest.

    Returns:
        manifest DataFrame
        dataset_report dict
    """
    raw_root = Path(raw_root).resolve()
    out_dir = Path(out_dir)

    if not raw_root.exists():
        raise FileNotFoundError(f"COIL raw root does not exist: {raw_root}")

    # Discover all COIL image files
    all_files = sorted(raw_root.glob(f"*.{image_ext}"))
    logger.info(f"Found {len(all_files)} .{image_ext} files in {raw_root}")

    records: list[ViewRecord] = []
    parse_errors: list[str] = []
    missing_angles: dict[int, list[int]] = {}  # obj_id -> list of missing angles

    # Group files by object
    obj_files: dict[int, dict[int, Path]] = {}  # obj_id -> {angle -> path}
    for fpath in all_files:
        parsed = parse_coil_filename(fpath.name)
        if parsed is None:
            parse_errors.append(f"Could not parse filename: {fpath.name}")
            continue
        obj_id, angle = parsed
        if obj_id not in obj_files:
            obj_files[obj_id] = {}
        if angle in obj_files[obj_id]:
            parse_errors.append(
                f"Duplicate angle {angle} for obj {obj_id}: "
                f"{obj_files[obj_id][angle].name} vs {fpath.name}"
            )
        obj_files[obj_id][angle] = fpath

    # Validate object count
    found_objects = sorted(obj_files.keys())
    if not allow_partial and len(found_objects) != COIL_N_OBJECTS:
        raise ValueError(
            f"Expected {COIL_N_OBJECTS} objects, found {len(found_objects)}. "
            f"Pass --allow_partial to continue anyway."
        )

    # Validate view count per object
    for obj_id in found_objects:
        missing = [a for a in COIL_ANGLES if a not in obj_files[obj_id]]
        if missing:
            missing_angles[obj_id] = missing
            if not allow_partial:
                raise ValueError(
                    f"Object {obj_id} is missing views at angles {missing}. "
                    f"Pass --allow_partial to continue anyway."
                )

    # Build records
    logger.info(f"Building manifest for {len(found_objects)} objects...")
    view_index_global = 0
    for obj_id in tqdm(sorted(found_objects), desc="Objects"):
        for angle in sorted(obj_files[obj_id].keys()):
            fpath = obj_files[obj_id][angle]

            # Read image dimensions
            try:
                with Image.open(fpath) as img:
                    width, height = img.size
                valid = True
                notes = None
            except Exception as e:
                width, height = 0, 0
                valid = False
                notes = f"Failed to open: {e}"
                parse_errors.append(f"Cannot open image {fpath}: {e}")

            # Compute hash
            file_hash = sha256_file(fpath) if compute_hashes else ""

            # Build globally unique IDs
            object_uid = f"COIL_obj_{obj_id:03d}"
            view_id = f"COIL_obj_{obj_id:03d}_az{angle:03d}"

            rec = ViewRecord(
                dataset="coil100",
                object_id=str(obj_id),
                object_uid=object_uid,
                category=None,       # COIL has no category labels
                product_id=None,
                view_id=view_id,
                view_index=view_index_global,
                azimuth_deg=float(angle),
                elevation_deg=0.0,   # COIL is equatorial turntable
                camera_id=None,
                image_path=str(fpath),
                mask_path=None,      # COIL has no separate masks
                depth_path=None,
                normal_path=None,
                split=None,          # assigned later by build_splits
                width=width,
                height=height,
                sha256=file_hash,
                valid=valid,
                notes=notes,
            )
            records.append(rec)
            view_index_global += 1

    # Build DataFrame
    df = pd.DataFrame([r.to_dict() for r in records])

    # Dataset report
    report = {
        "dataset": "coil100",
        "raw_root": str(raw_root),
        "n_objects_found": len(found_objects),
        "n_objects_expected": COIL_N_OBJECTS,
        "n_views_total": len(records),
        "n_views_expected": COIL_N_OBJECTS * COIL_N_VIEWS,
        "n_valid_images": int(df["valid"].sum()),
        "n_invalid_images": int((~df["valid"]).sum()),
        "parse_errors": parse_errors,
        "objects_with_missing_views": {
            str(k): v for k, v in missing_angles.items()
        },
        "allow_partial": allow_partial,
    }

    if parse_errors:
        logger.warning(f"{len(parse_errors)} parse errors encountered")
        for err in parse_errors[:10]:
            logger.warning(f"  {err}")

    logger.info(
        f"Manifest built: {len(found_objects)} objects, "
        f"{len(records)} views, {int(df['valid'].sum())} valid"
    )
    return df, report
