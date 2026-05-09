"""Config loading and resolution using OmegaConf."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str | Path) -> DictConfig:
    """Load a YAML config file and return an OmegaConf DictConfig."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg = OmegaConf.load(config_path)
    return cfg


def merge_configs(*configs: DictConfig | dict) -> DictConfig:
    """Merge multiple configs left-to-right (later configs override earlier)."""
    base = OmegaConf.create({})
    for cfg in configs:
        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)
        base = OmegaConf.merge(base, cfg)
    return base


def resolve_config(cfg: DictConfig) -> DictConfig:
    """Resolve interpolations in an OmegaConf config."""
    OmegaConf.resolve(cfg)
    return cfg


def save_config(cfg: DictConfig, path: str | Path) -> None:
    """Save config as YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        OmegaConf.save(cfg, f)


def config_to_dict(cfg: DictConfig) -> dict:
    """Convert OmegaConf config to plain Python dict."""
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def override_from_dotlist(cfg: DictConfig, overrides: list[str]) -> DictConfig:
    """Apply dotlist overrides like ['training.lr=1e-3', 'model.base_channels=32']."""
    override_cfg = OmegaConf.from_dotlist(overrides)
    return OmegaConf.merge(cfg, override_cfg)
