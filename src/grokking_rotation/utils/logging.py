"""Structured logging utilities. No WandB dependency."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Get a logger with console handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class JSONLWriter:
    """Append-only JSONL writer for metrics logging."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        """Append a record to the JSONL file."""
        record = {**record, "_timestamp": datetime.utcnow().isoformat()}
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=_json_default) + "\n")

    def read_all(self) -> list[dict]:
        """Read all records from the JSONL file."""
        if not self.path.exists():
            return []
        records = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records


def _json_default(obj: Any) -> Any:
    """JSON serialization fallback for non-serializable types."""
    if hasattr(obj, "item"):  # numpy/torch scalar
        return obj.item()
    if hasattr(obj, "tolist"):  # numpy array
        return obj.tolist()
    return str(obj)


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Save data as JSON with default serialization fallback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent, default=_json_default)


def load_json(path: str | Path) -> Any:
    """Load JSON from file."""
    with open(path) as f:
        return json.load(f)
