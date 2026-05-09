"""Dataset validation utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image
from tqdm import tqdm

from grokking_rotation.utils.logging import get_logger

logger = get_logger(__name__)


def validate_view_manifest_files(
    df: pd.DataFrame,
    check_images: bool = True,
    allow_partial: bool = False,
) -> dict:
    """
    Validate that all files referenced in the manifest actually exist and open.

    Returns a validation report dict.
    """
    report = {
        "n_rows": len(df),
        "n_valid_flag": int(df["valid"].sum()),
        "missing_files": [],
        "corrupt_images": [],
        "duplicate_view_ids": [],
        "duplicate_object_uids_per_angle": [],
        "angle_coverage": {},
    }

    # Check for duplicate view IDs
    dupes = df[df["view_id"].duplicated()]["view_id"].tolist()
    if dupes:
        report["duplicate_view_ids"] = dupes[:20]
        if not allow_partial:
            raise ValueError(f"Duplicate view_ids: {dupes[:5]}")

    # Check file existence and optionally open images
    missing = []
    corrupt = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Validating files"):
        p = Path(str(row["image_path"]))
        if not p.exists():
            missing.append(str(row["image_path"]))
            continue
        if check_images:
            try:
                with Image.open(p) as img:
                    img.verify()
            except Exception as e:
                corrupt.append({"path": str(p), "error": str(e)})

    report["missing_files"] = missing[:50]  # cap for readability
    report["n_missing_files"] = len(missing)
    report["corrupt_images"] = corrupt[:20]
    report["n_corrupt_images"] = len(corrupt)

    # Angle coverage per dataset
    if "dataset" in df.columns and "object_uid" in df.columns:
        for dataset_name, dataset_df in df.groupby("dataset"):
            obj_view_counts = dataset_df.groupby("object_uid")["azimuth_deg"].nunique()
            report["angle_coverage"][dataset_name] = {
                "min_views_per_object": int(obj_view_counts.min()),
                "max_views_per_object": int(obj_view_counts.max()),
                "mean_views_per_object": float(obj_view_counts.mean()),
                "n_objects": len(obj_view_counts),
            }

    report["passed"] = (
        report["n_missing_files"] == 0 and
        report["n_corrupt_images"] == 0 and
        len(report["duplicate_view_ids"]) == 0
    )
    return report


def write_validation_report(report: dict, out_dir: str | Path) -> None:
    """Write validation report as JSON and markdown."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    with open(out_dir / "validation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Markdown
    lines = ["# Dataset Validation Report\n"]
    lines.append(f"- Total rows: {report['n_rows']}")
    lines.append(f"- Valid flag: {report['n_valid_flag']}")
    lines.append(f"- Missing files: {report['n_missing_files']}")
    lines.append(f"- Corrupt images: {report['n_corrupt_images']}")
    lines.append(f"- Duplicate view IDs: {len(report['duplicate_view_ids'])}")
    lines.append(f"\n**Overall: {'PASSED' if report['passed'] else 'FAILED'}**\n")

    if report["missing_files"]:
        lines.append("\n## Missing Files (first 10)")
        for p in report["missing_files"][:10]:
            lines.append(f"  - {p}")

    if report["corrupt_images"]:
        lines.append("\n## Corrupt Images (first 10)")
        for entry in report["corrupt_images"][:10]:
            lines.append(f"  - {entry['path']}: {entry['error']}")

    if report["angle_coverage"]:
        lines.append("\n## Angle Coverage")
        for ds, cov in report["angle_coverage"].items():
            lines.append(f"\n### {ds}")
            for k, v in cov.items():
                lines.append(f"  - {k}: {v}")

    with open(out_dir / "validation_report.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(
        f"Validation report written to {out_dir}. "
        f"Status: {'PASSED' if report['passed'] else 'FAILED'}"
    )
