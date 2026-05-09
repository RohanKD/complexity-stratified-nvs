#!/usr/bin/env python
"""Prepare COIL-100 dataset: scan images, build manifest, validate, save."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make sure src/ is on the path when running as script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grokking_rotation.data.coil import build_coil_manifest
from grokking_rotation.data.manifest import save_view_manifest
from grokking_rotation.utils.logging import get_logger, save_json
from grokking_rotation.utils.paths import ensure_dir

logger = get_logger("prepare_coil")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare COIL-100 manifest from raw images."
    )
    p.add_argument("--raw_root", required=True, type=Path,
                   help="Root directory containing COIL-100 obj*.png files")
    p.add_argument("--out_dir", required=True, type=Path,
                   help="Output directory for manifest and report")
    p.add_argument("--image_ext", default="png",
                   help="Image extension (default: png)")
    p.add_argument("--allow_partial", action="store_true",
                   help="Allow fewer than 100 objects or fewer than 72 views per object")
    p.add_argument("--no_hashes", action="store_true",
                   help="Skip SHA-256 computation (faster but less auditable)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    logger.info(f"Preparing COIL-100 from {args.raw_root} -> {args.out_dir}")

    manifest_df, report = build_coil_manifest(
        raw_root=args.raw_root,
        out_dir=args.out_dir,
        image_ext=args.image_ext,
        allow_partial=args.allow_partial,
        compute_hashes=not args.no_hashes,
    )

    # Save manifest (parquet + csv)
    paths = save_view_manifest(manifest_df, args.out_dir)
    logger.info(f"Saved manifest: {paths['parquet']}")
    logger.info(f"Saved manifest: {paths['csv']}")

    # Save dataset report
    report_path = args.out_dir / "dataset_report.json"
    save_json(report, report_path)
    logger.info(f"Saved dataset report: {report_path}")

    # Print summary
    print(f"\n=== COIL-100 Manifest Summary ===")
    print(f"  Objects found:  {report['n_objects_found']} / {report['n_objects_expected']}")
    print(f"  Views total:    {report['n_views_total']} / {report['n_views_expected']}")
    print(f"  Valid images:   {report['n_valid_images']}")
    print(f"  Invalid images: {report['n_invalid_images']}")
    print(f"  Parse errors:   {len(report['parse_errors'])}")
    print(f"  Objects with missing views: {len(report['objects_with_missing_views'])}")
    print(f"  Output: {args.out_dir}")

    if report["parse_errors"] or report["n_invalid_images"] > 0:
        logger.warning("Manifest has errors — review dataset_report.json")
        sys.exit(1)


if __name__ == "__main__":
    main()
