"""I/O helpers for pandas DataFrames (parquet + csv)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_dataframe(df: pd.DataFrame, out_dir: str | Path, stem: str) -> dict[str, Path]:
    """Save DataFrame as both Parquet (canonical) and CSV (human-readable)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{stem}.parquet"
    csv_path = out_dir / f"{stem}.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    return {"parquet": parquet_path, "csv": csv_path}


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load manifest from parquet or csv based on extension."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported manifest format: {path.suffix}")
