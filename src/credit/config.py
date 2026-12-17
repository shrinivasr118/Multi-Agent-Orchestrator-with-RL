"""Dataclass-based YAML configuration loader."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    experiment_name: str = "week1_baseline"
    seed: int = 42
    results_dir: str = "results"
    max_exact_players: int = 20
    cost_lambda: float = 0.0

    def __post_init__(self) -> None:
        if not self.experiment_name:
            raise ValueError("experiment_name must be non-empty")
        if self.max_exact_players < 1:
            raise ValueError(f"max_exact_players must be >= 1, got {self.max_exact_players}")
        if self.cost_lambda < 0.0:
            raise ValueError(f"cost_lambda must be >= 0.0, got {self.cost_lambda}")

    @property
    def results_path(self) -> Path:
        """Return results_dir as an OS-independent Path."""
        return Path(self.results_dir)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated ExperimentConfig instance.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)

    if raw is None:
        data: dict[str, Any] = {}
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError(f"Config root must be a YAML mapping, got {type(raw).__name__}")

    valid_keys = {f.name for f in fields(ExperimentConfig)}
    unknown_keys = sorted(set(data) - valid_keys)
    if unknown_keys:
        raise ValueError(f"Unknown config keys in {config_path}: {unknown_keys}")

    return ExperimentConfig(**data)