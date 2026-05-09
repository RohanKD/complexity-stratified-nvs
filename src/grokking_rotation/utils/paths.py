"""Path utilities. No hardcoded personal directories."""
from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the root of this repository by finding pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not find repository root (no pyproject.toml found)")


def default_data_root() -> Path:
    """Return the default data directory (repo_root/data), overridable via env."""
    env_override = os.environ.get("GROKKING_DATA_ROOT")
    if env_override:
        return Path(env_override)
    return repo_root() / "data"


def default_runs_root() -> Path:
    """Return the default runs directory, overridable via env."""
    env_override = os.environ.get("GROKKING_RUNS_ROOT")
    if env_override:
        return Path(env_override)
    return repo_root() / "runs"


def default_results_root() -> Path:
    """Return the default results directory, overridable via env."""
    env_override = os.environ.get("GROKKING_RESULTS_ROOT")
    if env_override:
        return Path(env_override)
    return repo_root() / "results"


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist, return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    """Resolve a path, optionally relative to a base directory."""
    p = Path(path)
    if p.is_absolute():
        return p
    if base is not None:
        return (Path(base) / p).resolve()
    return p.resolve()
