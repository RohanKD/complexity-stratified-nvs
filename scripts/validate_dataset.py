#!/usr/bin/env python
"""Validate a dataset manifest: check files exist, images open, no duplicates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grokking_rotation.data.manifest import load_view_manifest
from grokking_rotation.data.validation import validate_view_manifest_files, write_validation_report
from grokking_rotation.utils.logging import get_logger

logger = get_logger("validate_dataset")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate a dataset manifest.")
    p.add_argument("--manifest", required=True, type=Path,
                   help="Path to manifest.parquet or manifest.csv")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Output directory for validation report (default: same as manifest)")
    p.add_argument("--skip_image_check", action="store_true",
                   help="Skip opening each image (faster)")
    p.add_argument("--allow_partial", action="store_true",
                   help="Do not fail on duplicate view IDs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest
    out_dir = args.out_dir or manifest_path.parent

    logger.info(f"Validating manifest: {manifest_path}")
    df = load_view_manifest(manifest_path)
    logger.info(f"Loaded {len(df)} rows")

    report = validate_view_manifest_files(
        df,
        check_images=not args.skip_image_check,
        allow_partial=args.allow_partial,
    )
    write_validation_report(report, out_dir)

    if report["passed"]:
        print(f"Validation PASSED: {len(df)} rows, 0 errors")
        sys.exit(0)
    else:
        print(f"Validation FAILED:")
        print(f"  Missing files: {report['n_missing_files']}")
        print(f"  Corrupt images: {report['n_corrupt_images']}")
        print(f"  Duplicate view IDs: {len(report['duplicate_view_ids'])}")
        print(f"  See: {out_dir}/validation_report.md")
        sys.exit(1)


if __name__ == "__main__":
    main()
