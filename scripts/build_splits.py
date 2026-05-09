#!/usr/bin/env python
"""Build train/test splits with strict leakage control and pair manifests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grokking_rotation.data.manifest import load_view_manifest
from grokking_rotation.data.splits import build_splits, build_pair_manifest, assert_no_leakage
from grokking_rotation.data.manifest import save_pair_manifest
from grokking_rotation.utils.logging import get_logger

logger = get_logger("build_splits")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build train/test splits and pair manifests."
    )
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--dataset", required=True, choices=["coil100", "abo"])
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--n_test_objects", type=int, default=20)
    p.add_argument("--n_train_objects", type=str, default="10",
                   help="Int or comma-separated list for data-scale experiments, e.g. '10,40,80'")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_name", type=str, default=None,
                   help="Split subdirectory name (default: seed_{seed})")
    p.add_argument("--deltas_deg", type=str, default="90",
                   help="Comma-separated delta angles for pair manifests, e.g. '30,60,90,120,180'")
    p.add_argument("--fixed_test_objects", type=Path, default=None,
                   help="Path to text file with fixed test object UIDs (one per line)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Parse n_train_objects
    n_train_raw = args.n_train_objects.strip()
    if "," in n_train_raw:
        n_train_objects = [int(x.strip()) for x in n_train_raw.split(",")]
    else:
        n_train_objects = int(n_train_raw)

    # Parse deltas
    deltas_deg = [float(x.strip()) for x in args.deltas_deg.split(",")]

    split_name = args.split_name or f"seed_{args.seed}"

    # Load manifest
    logger.info(f"Loading manifest: {args.manifest}")
    manifest = load_view_manifest(args.manifest)
    logger.info(f"  {manifest['object_uid'].nunique()} objects, {len(manifest)} views")

    # Load fixed test split if provided
    fixed_test = None
    if args.fixed_test_objects is not None:
        with open(args.fixed_test_objects) as f:
            fixed_test = [line.strip() for line in f if line.strip()]
        logger.info(f"Using fixed test split: {len(fixed_test)} objects")

    # Build splits
    splits = build_splits(
        manifest=manifest,
        dataset=args.dataset,
        n_test_objects=args.n_test_objects,
        n_train_objects=n_train_objects,
        seed=args.seed,
        fixed_test_split=fixed_test,
        out_dir=args.out_dir,
        split_name=split_name,
    )

    # Re-verify leakage after loading
    test_objects = splits["test"]
    for key, objs in splits.items():
        if key != "test":
            assert_no_leakage(objs, test_objects)

    # Build pair manifests for each split
    pairs_dir = args.out_dir / split_name / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    # Test pairs (deterministic, all deltas)
    logger.info(f"Building test pair manifests (deltas={deltas_deg})...")
    test_pairs = build_pair_manifest(
        manifest=manifest,
        object_uids=test_objects,
        deltas_deg=deltas_deg,
        split="test",
    )
    save_pair_manifest(test_pairs, pairs_dir, stem="test_pairs")
    logger.info(f"  Test pairs: {len(test_pairs)}")

    # Train pairs (for each training set size)
    for key, train_objs in splits.items():
        if key == "test":
            continue
        logger.info(f"Building {key} pair manifests...")
        train_pairs = build_pair_manifest(
            manifest=manifest,
            object_uids=train_objs,
            deltas_deg=deltas_deg,
            split="train",
        )
        save_pair_manifest(train_pairs, pairs_dir, stem=f"{key}_pairs")
        logger.info(f"  {key} pairs: {len(train_pairs)}")

    print(f"\n=== Splits Summary ===")
    for key, objs in splits.items():
        print(f"  {key}: {len(objs)} objects")
    print(f"  Deltas: {deltas_deg}")
    print(f"  Output: {args.out_dir / split_name}")


if __name__ == "__main__":
    main()
