"""Shared pytest fixtures for grokking-rotation tests."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

# Try to find real COIL data; tests will skip if not found
COIL_ROOT = Path("/home/rohan/perspective/coil-100/coil-100")


@pytest.fixture(scope="session")
def coil_root() -> Path | None:
    """Return COIL root if available, else None."""
    if COIL_ROOT.exists():
        return COIL_ROOT
    return None


@pytest.fixture(scope="session")
def tiny_coil_dir(tmp_path_factory) -> Path:
    """Create a tiny synthetic COIL-like directory with 3 objects x 4 views for unit tests.

    NOTE: These are synthetic images for testing the parsing/manifest logic ONLY.
    They do NOT constitute real data for experiments.
    """
    d = tmp_path_factory.mktemp("tiny_coil")
    # 3 objects, 4 angles each
    for obj_id in [1, 2, 3]:
        for angle in [0, 90, 180, 270]:
            img = Image.new("RGB", (128, 128), color=(obj_id * 40, angle // 4, 100))
            img.save(d / f"obj{obj_id}__{angle}.png")
    return d


@pytest.fixture(scope="session")
def tiny_manifest(tiny_coil_dir) -> pd.DataFrame:
    """Build a manifest from the tiny COIL dir."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from grokking_rotation.data.coil import build_coil_manifest
    df, _ = build_coil_manifest(
        raw_root=tiny_coil_dir,
        out_dir=tiny_coil_dir / "processed",
        allow_partial=True,
        compute_hashes=False,
    )
    return df
