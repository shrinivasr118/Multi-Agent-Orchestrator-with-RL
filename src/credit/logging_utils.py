"""Structured JSONL logging helper for experiment metrics and events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _json_default(obj: Any) -> Any:
    """Serialize Path and NumPy types cleanly for JSONL output."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class JSONLLogger:
    """Append structured dictionary records as JSON lines under `results/`."""

    def __init__(self, filename: str, results_dir: str | Path = "results") -> None:
        if not filename:
            raise ValueError("filename must be non-empty")
        self.path = Path(results_dir) / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: Mapping[str, Any]) -> None:
        """Append one record with a UTC timestamp to the JSONL file."""
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **record,
        }
        line = json.dumps(payload, default=_json_default)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")