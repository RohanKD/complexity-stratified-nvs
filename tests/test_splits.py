"""Tests for split generation and leakage control."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from grokking_rotation.data.splits import build_splits, assert_no_leakage, load_split


def test_train_test_disjoint(tiny_manifest, tmp_path):
    """Train and test object sets must be strictly disjoint."""
    splits = build_splits(
        manifest=tiny_manifest,
        dataset="coil100",
        n_test_objects=1,
        n_train_objects=1,
        seed=42,
        out_dir=tmp_path,
    )
    train = set(splits["train"])
    test = set(splits["test"])
    assert train.isdisjoint(test), f"Overlap: {train & test}"


def test_assert_no_leakage_passes():
    """assert_no_leakage should not raise when sets are disjoint."""
    assert_no_leakage(["A", "B"], ["C", "D"])


def test_assert_no_leakage_fails():
    """assert_no_leakage must raise when sets overlap."""
    with pytest.raises(AssertionError, match="FATAL LEAKAGE"):
        assert_no_leakage(["A", "B"], ["B", "C"])


def test_fixed_test_set_consistent(tiny_manifest, tmp_path):
    """Fixed test set must remain the same regardless of n_train_objects."""
    fixed_test = ["COIL_obj_001"]
    splits1 = build_splits(
        manifest=tiny_manifest,
        dataset="coil100",
        n_test_objects=1,
        n_train_objects=1,
        seed=42,
        fixed_test_split=fixed_test,
        out_dir=tmp_path / "s1",
    )
    splits2 = build_splits(
        manifest=tiny_manifest,
        dataset="coil100",
        n_test_objects=1,
        n_train_objects=2,
        seed=42,
        fixed_test_split=fixed_test,
        out_dir=tmp_path / "s2",
    )
    assert splits1["test"] == splits2["test"], "Fixed test set changed across n_train runs"


def test_split_files_saved(tiny_manifest, tmp_path):
    """Split files must be saved to disk."""
    build_splits(
        manifest=tiny_manifest,
        dataset="coil100",
        n_test_objects=1,
        n_train_objects=1,
        seed=42,
        out_dir=tmp_path,
        split_name="mysplit",
    )
    assert (tmp_path / "mysplit" / "test_objects.txt").exists()
    assert (tmp_path / "mysplit" / "train_objects.txt").exists()
    assert (tmp_path / "mysplit" / "split_manifest.json").exists()


def test_train_objects_not_from_test_pool(tiny_manifest, tmp_path):
    """Training objects must only come from non-test pool."""
    splits = build_splits(
        manifest=tiny_manifest,
        dataset="coil100",
        n_test_objects=1,
        n_train_objects=2,
        seed=42,
        out_dir=tmp_path,
    )
    test_set = set(splits["test"])
    train_set = set(splits["train"])
    assert not train_set.intersection(test_set)


def test_deterministic_splits(tiny_manifest, tmp_path):
    """Same seed must produce identical splits."""
    s1 = build_splits(tiny_manifest, "coil100", 1, 1, seed=42, out_dir=tmp_path / "a")
    s2 = build_splits(tiny_manifest, "coil100", 1, 1, seed=42, out_dir=tmp_path / "b")
    assert s1["test"] == s2["test"]
    assert s1["train"] == s2["train"]
