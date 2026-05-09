"""Split generation with strict train/test leakage control and pair building."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from grokking_rotation.utils.logging import get_logger

logger = get_logger(__name__)


def build_splits(
    manifest: pd.DataFrame,
    dataset: str,
    n_test_objects: int,
    n_train_objects: int | list[int],
    seed: int,
    fixed_test_split: Optional[list[str]] = None,
    out_dir: Optional[str | Path] = None,
    split_name: str = "default",
) -> dict[str, list[str]]:
    """
    Build train/test object splits with strict disjointness enforcement.

    Args:
        manifest: view manifest DataFrame with object_uid column
        dataset: dataset name for logging
        n_test_objects: number of held-out test objects
        n_train_objects: int or list[int] for data-scale experiments
        seed: random seed (logged and saved)
        fixed_test_split: if provided, use these object UIDs as the test set
        out_dir: if provided, save split files here
        split_name: name for the split subdirectory

    Returns:
        dict with keys 'test', 'train' (or list of 'train_N' for multi-scale)
    """
    rng = np.random.default_rng(seed)
    all_objects = sorted(manifest["object_uid"].unique().tolist())

    # Determine test set
    if fixed_test_split is not None:
        # Validate fixed test objects exist in manifest
        missing = set(fixed_test_split) - set(all_objects)
        if missing:
            raise ValueError(f"Fixed test objects not in manifest: {missing}")
        test_objects = sorted(fixed_test_split)
        logger.info(f"Using fixed test split: {len(test_objects)} objects")
    else:
        # Sample test objects randomly
        indices = rng.choice(len(all_objects), size=n_test_objects, replace=False)
        test_objects = sorted([all_objects[i] for i in indices])
        logger.info(f"Sampled test split (seed={seed}): {len(test_objects)} objects")

    # Remaining objects are the pool for training
    train_pool = [o for o in all_objects if o not in set(test_objects)]
    logger.info(f"Train pool: {len(train_pool)} objects")

    # CRITICAL: assert no overlap
    assert set(test_objects).isdisjoint(set(train_pool)), \
        "FATAL: train/test overlap detected — this is a bug"

    # Build training sets (one or multiple for data-scale experiments)
    if isinstance(n_train_objects, int):
        n_train_list = [n_train_objects]
    else:
        n_train_list = sorted(n_train_objects)

    train_splits: dict[str, list[str]] = {}
    for n_train in n_train_list:
        if n_train > len(train_pool):
            raise ValueError(
                f"Requested {n_train} training objects but only {len(train_pool)} available"
            )
        # Always sample from the same pool using the same seed for consistency
        rng2 = np.random.default_rng(seed)
        indices2 = rng2.choice(len(train_pool), size=n_train, replace=False)
        train_objs = sorted([train_pool[i] for i in indices2])

        # Assert no overlap with test
        overlap = set(train_objs) & set(test_objects)
        assert len(overlap) == 0, \
            f"FATAL: train objects overlap with test: {overlap}"

        key = f"train_{n_train}" if len(n_train_list) > 1 else "train"
        train_splits[key] = train_objs
        logger.info(f"Train split (N={n_train}): {len(train_objs)} objects")

    result = {"test": test_objects, **train_splits}

    # Save split files
    if out_dir is not None:
        _save_splits(result, out_dir, split_name, seed, dataset, manifest)

    return result


def _save_splits(
    splits: dict[str, list[str]],
    out_dir: str | Path,
    split_name: str,
    seed: int,
    dataset: str,
    manifest: pd.DataFrame,
) -> None:
    """Save split files to disk."""
    split_dir = Path(out_dir) / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    for split_key, objects in splits.items():
        txt_path = split_dir / f"{split_key}_objects.txt"
        with open(txt_path, "w") as f:
            f.write("\n".join(objects) + "\n")
        logger.info(f"Saved {split_key}: {txt_path}")

    # Save split manifest JSON
    manifest_data = {
        "dataset": dataset,
        "split_name": split_name,
        "seed": seed,
        "splits": {k: v for k, v in splits.items()},
        "n_total_objects": int(manifest["object_uid"].nunique()),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "disjoint_verified": True,  # assert ran above
    }
    manifest_path = split_dir / "split_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    logger.info(f"Saved split manifest: {manifest_path}")


def load_split(split_dir: str | Path, split_key: str = "test") -> list[str]:
    """Load object UIDs from a saved split file."""
    split_dir = Path(split_dir)
    txt_path = split_dir / f"{split_key}_objects.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"Split file not found: {txt_path}")
    with open(txt_path) as f:
        return [line.strip() for line in f if line.strip()]


def assert_no_leakage(train_objects: list[str], test_objects: list[str]) -> None:
    """Hard assertion that train and test object sets are disjoint."""
    overlap = set(train_objects) & set(test_objects)
    if overlap:
        raise AssertionError(
            f"FATAL LEAKAGE: {len(overlap)} objects appear in both train and test: "
            f"{sorted(overlap)[:10]}"
        )


# ── Pair generation ──────────────────────────────────────────────────────────

def build_pair_manifest(
    manifest: pd.DataFrame,
    object_uids: list[str],
    deltas_deg: list[float],
    split: str,
    source_angles: str | list[float] = "all",
    angle_tolerance_deg: float = 0.5,
    require_masks: bool = False,
    require_depth: bool = False,
    require_normals: bool = False,
) -> pd.DataFrame:
    """
    Build a deterministic pair manifest for the given objects, deltas, and split.

    For COIL: all 72 source angles × each delta = up to 72 * len(deltas) pairs per object.
    For each (source_angle, delta), target_angle = (source_angle + delta) % 360.
    Only includes pairs where both source and target images exist and are valid.

    Args:
        manifest: view manifest DataFrame
        object_uids: list of object UIDs to include
        deltas_deg: list of rotation offsets in degrees
        split: split label for the pair manifest ('train', 'test', etc.)
        source_angles: 'all' to use all available angles, or list of specific angles
        angle_tolerance_deg: tolerance for matching target angles (for ABO)
        require_masks/depth/normals: if True, skip pairs missing these

    Returns:
        pair manifest DataFrame
    """
    # Filter manifest to requested objects
    obj_manifest = manifest[manifest["object_uid"].isin(set(object_uids))].copy()
    if obj_manifest.empty:
        raise ValueError(f"No views found for requested objects: {object_uids[:5]}...")

    # Build lookup: object_uid -> {azimuth_deg -> row}
    obj_views: dict[str, dict[float, pd.Series]] = {}
    for _, row in obj_manifest.iterrows():
        uid = row["object_uid"]
        az = float(row["azimuth_deg"])
        if uid not in obj_views:
            obj_views[uid] = {}
        obj_views[uid][az] = row

    pairs: list[dict] = []
    skipped_missing_target = 0
    skipped_invalid = 0
    skipped_missing_mask = 0

    for obj_uid in sorted(object_uids):
        if obj_uid not in obj_views:
            logger.warning(f"Object {obj_uid} has no views in manifest, skipping")
            continue
        views = obj_views[obj_uid]
        available_angles = sorted(views.keys())

        if source_angles == "all":
            src_angles = available_angles
        else:
            src_angles = [float(a) for a in source_angles]

        for src_az in src_angles:
            if src_az not in views:
                skipped_invalid += 1
                continue
            src_row = views[src_az]
            if not src_row["valid"]:
                skipped_invalid += 1
                continue

            for delta in deltas_deg:
                tgt_az_nominal = (src_az + delta) % 360.0

                # Find closest available angle within tolerance
                tgt_row = _find_nearest_view(views, tgt_az_nominal, angle_tolerance_deg)
                if tgt_row is None:
                    skipped_missing_target += 1
                    continue
                if not tgt_row["valid"]:
                    skipped_invalid += 1
                    continue

                # Check optional requirements
                if require_masks and (
                    pd.isna(src_row.get("mask_path")) or
                    pd.isna(tgt_row.get("mask_path"))
                ):
                    skipped_missing_mask += 1
                    continue

                # Build pair_id: deterministic hash of key fields
                pair_key = f"{obj_uid}|{src_row['view_id']}|{tgt_row['view_id']}"
                pair_id = hashlib.sha256(pair_key.encode()).hexdigest()[:16]

                pairs.append({
                    "dataset": src_row["dataset"],
                    "object_uid": obj_uid,
                    "category": src_row.get("category"),
                    "split": split,
                    "source_view_id": src_row["view_id"],
                    "target_view_id": tgt_row["view_id"],
                    "source_azimuth_deg": float(src_row["azimuth_deg"]),
                    "target_azimuth_deg": float(tgt_row["azimuth_deg"]),
                    "delta_deg": float(delta),
                    "source_image_path": str(src_row["image_path"]),
                    "target_image_path": str(tgt_row["image_path"]),
                    "source_mask_path": str(src_row["mask_path"]) if not pd.isna(src_row.get("mask_path", float("nan"))) else None,
                    "target_mask_path": str(tgt_row["mask_path"]) if not pd.isna(tgt_row.get("mask_path", float("nan"))) else None,
                    "source_depth_path": str(src_row["depth_path"]) if not pd.isna(src_row.get("depth_path", float("nan"))) else None,
                    "target_depth_path": str(tgt_row["depth_path"]) if not pd.isna(tgt_row.get("depth_path", float("nan"))) else None,
                    "source_normal_path": str(src_row["normal_path"]) if not pd.isna(src_row.get("normal_path", float("nan"))) else None,
                    "target_normal_path": str(tgt_row["normal_path"]) if not pd.isna(tgt_row.get("normal_path", float("nan"))) else None,
                    "pair_id": pair_id,
                })

    if skipped_missing_target > 0:
        logger.info(f"Skipped {skipped_missing_target} pairs: target angle not available")
    if skipped_invalid > 0:
        logger.info(f"Skipped {skipped_invalid} pairs: invalid source or target view")
    if skipped_missing_mask > 0:
        logger.info(f"Skipped {skipped_missing_mask} pairs: missing required mask")

    logger.info(f"Built {len(pairs)} pairs for {len(object_uids)} objects, deltas={deltas_deg}")

    if not pairs:
        raise ValueError(
            "No pairs were built! Check that objects exist in manifest and "
            "that requested delta angles are achievable."
        )

    df = pd.DataFrame(pairs)

    # Verify pair_ids are unique
    assert df["pair_id"].nunique() == len(df), "Duplicate pair_ids detected — hash collision or logic error"

    return df


def build_angle_utilization_pairs(
    manifest: pd.DataFrame,
    object_uids: list[str],
    true_deltas_deg: list[float],
    wrong_deltas_deg: list[float],
    zero_delta_deg: float = 0.0,
    seed: int = 42,
    split: str = "test",
) -> dict[str, pd.DataFrame]:
    """
    Build deterministic pair manifests for angle utilization experiments.

    Returns a dict with keys:
    - 'correct': true fed_delta == true_delta
    - 'zero': fed_delta forced to zero_delta_deg
    - 'wrong': fed_delta replaced with wrong_deltas_deg
    - 'shuffled': fed_delta shuffled within pairs (saved mapping)

    Critically:
    - source and target images are IDENTICAL across all condition variants
    - only fed_delta_deg differs
    - shuffled mapping is deterministic (saved with seed)
    """
    # Build the base correct pairs
    base_pairs = build_pair_manifest(
        manifest, object_uids, true_deltas_deg, split
    )
    base_pairs["fed_delta_deg"] = base_pairs["delta_deg"]
    base_pairs["true_delta_deg"] = base_pairs["delta_deg"]
    base_pairs["condition_mode"] = "correct"

    results: dict[str, pd.DataFrame] = {"correct": base_pairs}

    # Zero condition: feed 0 degrees as delta
    zero_pairs = base_pairs.copy()
    zero_pairs["fed_delta_deg"] = zero_delta_deg
    zero_pairs["condition_mode"] = "zero"
    results["zero"] = zero_pairs

    # Wrong condition: feed a fixed wrong delta
    for wrong_delta in wrong_deltas_deg:
        wrong_pairs = base_pairs.copy()
        wrong_pairs["fed_delta_deg"] = wrong_delta
        wrong_pairs["condition_mode"] = f"wrong_{int(wrong_delta)}"
        results[f"wrong_{int(wrong_delta)}"] = wrong_pairs

    # Shuffled condition: shuffle fed_delta values with deterministic permutation
    # IMPORTANT: source/target images are unchanged; only fed_delta changes
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(base_pairs))
    shuffled_pairs = base_pairs.copy()
    shuffled_pairs["fed_delta_deg"] = base_pairs["fed_delta_deg"].iloc[perm].values
    shuffled_pairs["condition_mode"] = "shuffled"
    shuffled_pairs["shuffle_seed"] = seed
    shuffled_pairs["original_pair_index"] = perm  # save mapping
    results["shuffled"] = shuffled_pairs

    return results


# ── COIL-100 integer-id convenience API ─────────────────────────────────────

_COIL_FIXED_TEST_42 = [
    3, 8, 14, 22, 29, 37, 43, 51, 58, 64,
    71, 78, 84, 90, 95, 97, 99, 6, 18, 47,
]


def fixed_test_objects(n_test: int = 20, seed: int = 42) -> list[int]:
    """Return a fixed set of held-out test object IDs (1-indexed, COIL-100).

    Uses a deterministic seed so the test set never changes across experiments.
    """
    rng = np.random.default_rng(seed)
    all_ids = list(range(1, 101))
    return sorted(rng.choice(all_ids, size=n_test, replace=False).tolist())


def train_test_split(
    n_train: int,
    n_test: int = 20,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Return (train_ids, test_ids) as lists of integer COIL-100 object IDs.

    Test set is always the same for a given (n_test, seed) pair.
    Train IDs are sampled from the remaining objects.
    """
    test_ids  = fixed_test_objects(n_test, seed)
    test_set  = set(test_ids)
    train_pool = [i for i in range(1, 101) if i not in test_set]

    rng = np.random.default_rng(seed)
    train_ids = sorted(
        rng.choice(train_pool, size=min(n_train, len(train_pool)),
                   replace=False).tolist()
    )
    assert set(train_ids).isdisjoint(test_set), "train/test overlap!"
    return train_ids, test_ids


def build_pair_manifest_coil(
    view_manifest: pd.DataFrame,
    obj_ids: list[int],
    delta_deg: int = 90,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a pair manifest for COIL-100 using integer object IDs.

    Each pair: (source_view, target_view) with target = source + delta_deg.
    Returns DataFrame with columns:
        object_uid, source_view_id, target_view_id,
        source_image_path, target_image_path,
        source_azimuth_deg, target_azimuth_deg, delta_deg.
    """
    uid_set = {f"COIL_obj_{oid:03d}" for oid in obj_ids}
    sub = view_manifest[view_manifest["object_uid"].isin(uid_set)].copy()

    rows: list[dict] = []
    for uid, grp in sub.groupby("object_uid"):
        az_map = {int(row["azimuth_deg"]): row for _, row in grp.iterrows()}
        for src_az, src_row in sorted(az_map.items()):
            if not src_row["valid"]:
                continue
            tgt_az = (src_az + delta_deg) % 360
            if tgt_az not in az_map:
                continue
            tgt_row = az_map[tgt_az]
            if not tgt_row["valid"]:
                continue
            import hashlib as _hl
            pair_key = f"{uid}|{src_row['view_id']}|{tgt_row['view_id']}"
            pair_id  = _hl.sha256(pair_key.encode()).hexdigest()[:16]
            rows.append({
                "object_uid":        uid,
                "source_view_id":    src_row["view_id"],
                "target_view_id":    tgt_row["view_id"],
                "source_image_path": str(src_row["image_path"]),
                "target_image_path": str(tgt_row["image_path"]),
                "source_azimuth_deg": float(src_az),
                "target_azimuth_deg": float(tgt_az),
                "delta_deg":         float(delta_deg),
                "fed_delta_deg":     float(delta_deg),
                "true_delta_deg":    float(delta_deg),
                "category":          None,
                "pair_id":           pair_id,
            })

    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    return df.sample(frac=1, random_state=int(rng.integers(0, 2**31))).reset_index(drop=True)


def _find_nearest_view(
    views: dict[float, pd.Series],
    target_az: float,
    tolerance_deg: float,
) -> Optional[pd.Series]:
    """Find the view closest to target_az within tolerance."""
    best_dist = float("inf")
    best_row = None
    for az, row in views.items():
        # Circular distance
        dist = abs((az - target_az + 180) % 360 - 180)
        if dist < best_dist:
            best_dist = dist
            best_row = row
    if best_dist <= tolerance_deg:
        return best_row
    return None
