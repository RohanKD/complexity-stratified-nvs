"""Tests for pair manifest generation."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from grokking_rotation.data.splits import build_pair_manifest, build_angle_utilization_pairs


def test_coil_delta90_wraps_correctly(tiny_manifest):
    """angle 270 + delta 90 should wrap to 0."""
    pairs = build_pair_manifest(
        manifest=tiny_manifest,
        object_uids=tiny_manifest["object_uid"].unique().tolist(),
        deltas_deg=[90.0],
        split="test",
        angle_tolerance_deg=1.0,
    )
    # Find pair with source_azimuth_deg == 270
    wrapped = pairs[pairs["source_azimuth_deg"] == 270.0]
    if len(wrapped) > 0:
        assert (wrapped["target_azimuth_deg"] == 0.0).all(), \
            f"Expected target 0 for source 270 + delta 90, got {wrapped['target_azimuth_deg'].tolist()}"


def test_pair_manifest_deterministic(tiny_manifest):
    """Same inputs must produce identical pair manifests."""
    objs = tiny_manifest["object_uid"].unique().tolist()
    pairs1 = build_pair_manifest(tiny_manifest, objs, [90.0], "test")
    pairs2 = build_pair_manifest(tiny_manifest, objs, [90.0], "test")
    assert list(pairs1["pair_id"]) == list(pairs2["pair_id"])
    assert list(pairs1["source_image_path"]) == list(pairs2["source_image_path"])


def test_pair_ids_unique(tiny_manifest):
    """All pair IDs must be unique."""
    objs = tiny_manifest["object_uid"].unique().tolist()
    pairs = build_pair_manifest(tiny_manifest, objs, [90.0], "test")
    assert pairs["pair_id"].nunique() == len(pairs), "Duplicate pair_ids found"


def test_no_self_pairs(tiny_manifest):
    """Source and target view IDs must differ."""
    objs = tiny_manifest["object_uid"].unique().tolist()
    pairs = build_pair_manifest(tiny_manifest, objs, [90.0], "test")
    self_pairs = pairs[pairs["source_view_id"] == pairs["target_view_id"]]
    assert len(self_pairs) == 0, f"Found {len(self_pairs)} self-pairs"


def test_pair_delta_matches(tiny_manifest):
    """delta_deg must equal target_azimuth - source_azimuth (mod 360) within tolerance."""
    objs = tiny_manifest["object_uid"].unique().tolist()
    for delta in [90.0, 180.0]:
        pairs = build_pair_manifest(tiny_manifest, objs, [delta], "test")
        for _, row in pairs.iterrows():
            actual_delta = (row["target_azimuth_deg"] - row["source_azimuth_deg"]) % 360
            assert abs(actual_delta - delta) < 1.0, \
                f"Delta mismatch: expected {delta}, got {actual_delta}"


def test_shuffled_condition_keeps_source_target(tiny_manifest):
    """Shuffled condition must not change source or target images."""
    objs = tiny_manifest["object_uid"].unique().tolist()
    conditions = build_angle_utilization_pairs(
        manifest=tiny_manifest,
        object_uids=objs,
        true_deltas_deg=[90.0],
        wrong_deltas_deg=[180.0],
        seed=42,
        split="test",
    )
    correct = conditions["correct"]
    shuffled = conditions["shuffled"]

    # Same number of rows
    assert len(correct) == len(shuffled)
    # Same source and target images
    assert list(correct["source_image_path"]) == list(shuffled["source_image_path"])
    assert list(correct["target_image_path"]) == list(shuffled["target_image_path"])
    # fed_delta must be a permutation of the original deltas
    assert sorted(correct["fed_delta_deg"]) == sorted(shuffled["fed_delta_deg"])


def test_pair_manifest_required_columns(tiny_manifest):
    """Pair manifest must have all required columns."""
    from grokking_rotation.data.schemas import PAIR_MANIFEST_COLUMNS
    objs = tiny_manifest["object_uid"].unique().tolist()
    pairs = build_pair_manifest(tiny_manifest, objs, [90.0], "test")
    for col in PAIR_MANIFEST_COLUMNS:
        assert col in pairs.columns, f"Missing required column: {col}"


def test_dataset_returns_correct_tensor_shapes(tiny_manifest, tmp_path):
    """PairedViewDataset must return correct tensor shapes."""
    from grokking_rotation.data.paired_view_dataset import PairedViewDataset
    objs = tiny_manifest["object_uid"].unique().tolist()
    pairs = build_pair_manifest(tiny_manifest, objs, [90.0], "test")

    ds = PairedViewDataset(pair_manifest=pairs, image_size=64)
    assert len(ds) == len(pairs)

    item = ds[0]
    assert item["source_image"].shape == (3, 64, 64)
    assert item["target_image"].shape == (3, 64, 64)
    assert item["delta_sincos"].shape == (2,)
    assert item["source_image"].min() >= 0.0
    assert item["source_image"].max() <= 1.0


def test_dataset_sin_cos_encoding(tiny_manifest):
    """delta_sincos must be [sin(delta_rad), cos(delta_rad)]."""
    from grokking_rotation.data.paired_view_dataset import PairedViewDataset
    objs = tiny_manifest["object_uid"].unique().tolist()
    pairs = build_pair_manifest(tiny_manifest, objs, [90.0], "test")

    ds = PairedViewDataset(pair_manifest=pairs, image_size=32)
    item = ds[0]

    delta_rad = math.radians(item["fed_delta_deg"])
    expected_sin = math.sin(delta_rad)
    expected_cos = math.cos(delta_rad)
    assert abs(item["delta_sincos"][0].item() - expected_sin) < 1e-5
    assert abs(item["delta_sincos"][1].item() - expected_cos) < 1e-5
