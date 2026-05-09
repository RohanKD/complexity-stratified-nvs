"""Tests for manifest schema and loading."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from grokking_rotation.data.schemas import (
    VIEW_MANIFEST_COLUMNS,
    PAIR_MANIFEST_COLUMNS,
    validate_view_manifest,
    validate_pair_manifest,
)


def test_view_manifest_required_columns(tiny_manifest):
    """All required columns must be present in manifest."""
    for col in VIEW_MANIFEST_COLUMNS:
        assert col in tiny_manifest.columns, f"Missing required column: {col}"


def test_view_manifest_no_duplicate_view_ids(tiny_manifest):
    """view_id must be unique across all rows."""
    assert not tiny_manifest["view_id"].duplicated().any(), "Duplicate view_ids found"


def test_view_manifest_object_uid_format(tiny_manifest):
    """object_uid must have COIL_ prefix for COIL data."""
    for uid in tiny_manifest["object_uid"].unique():
        assert uid.startswith("COIL_"), f"object_uid {uid!r} does not start with COIL_"


def test_view_manifest_azimuth_range(tiny_manifest):
    """Azimuth degrees must be in [0, 360)."""
    assert (tiny_manifest["azimuth_deg"] >= 0).all()
    assert (tiny_manifest["azimuth_deg"] < 360).all()


def test_view_manifest_valid_flag(tiny_manifest):
    """All tiny test images should be valid (we created them ourselves)."""
    assert tiny_manifest["valid"].all(), "Some test images are flagged invalid"


def test_validate_view_manifest_catches_missing_column():
    """validate_view_manifest should catch missing required columns."""
    df = pd.DataFrame({"dataset": ["coil100"], "object_id": ["1"]})
    errors = validate_view_manifest(df)
    assert len(errors) > 0
    assert any("Missing required column" in e for e in errors)


def test_validate_view_manifest_passes_on_good_data(tiny_manifest):
    """validate_view_manifest should return no errors for well-formed manifest."""
    errors = validate_view_manifest(tiny_manifest)
    assert errors == [], f"Unexpected errors: {errors}"


def test_manifest_load_save_roundtrip(tiny_manifest, tmp_path):
    """Saving and reloading manifest should preserve all data."""
    from grokking_rotation.data.manifest import save_view_manifest
    from grokking_rotation.utils.io import load_manifest

    save_view_manifest(tiny_manifest, tmp_path)
    reloaded = load_manifest(tmp_path / "manifest.parquet")

    assert len(reloaded) == len(tiny_manifest)
    assert set(reloaded.columns) == set(tiny_manifest.columns)
